/***
 * @Author: dongtaihong 2396203400@qq.com
 * Local adaptation: execution-state initialization and checked planner output.
 */
#include "../include/em_planner.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

void EMPlanner::UpdateState(const TrajectoryPoint& state,
                            const CartesianMotion& motion,
                            const std::vector<Obstacle>& obstacles) {
  start_point_ = state;
  motion_ = motion;
  has_motion_ = true;
  obs_ = obstacles;
  st_path_.clear();
}

bool EMPlanner::Fail(const std::string& message) {
  last_error_ = message;
  dp_path_.clear();
  qp_path_.clear();
  dp_speed_.clear();
  qp_speed_.clear();
  st_path_.clear();
  return false;
}

bool EMPlanner::mergeTrajectory(std::vector<TrajectoryPoint>& path,
                                std::vector<TrajectoryPoint>& speed) {
  if (path.size() < 2 || speed.empty()) return false;
  for (auto& point : speed) {
    const double station = point.frenet_info.s;
    if (!std::isfinite(station) || station < path.front().frenet_info.s - 1e-3 ||
        station > path.back().frenet_info.s + 1e-3) return false;
    auto right = std::lower_bound(path.begin(), path.end(), station,
        [](const TrajectoryPoint& p, double value) { return p.frenet_info.s < value; });
    if (right == path.begin()) ++right;
    if (right == path.end()) --right;
    const auto& a = *(right - 1);
    const auto& b = *right;
    const double ds = b.frenet_info.s - a.frenet_info.s;
    if (!(ds > 0)) return false;
    const double u = std::max(0.0, std::min(1.0, (station - a.frenet_info.s) / ds));
    point.xg = a.xg + u * (b.xg - a.xg);
    point.yg = a.yg + u * (b.yg - a.yg);
    point.length = a.length + u * (b.length - a.length);
    const double angle_delta = std::atan2(std::sin(b.global_angle - a.global_angle),
                                        std::cos(b.global_angle - a.global_angle));
    point.global_angle = a.global_angle + u * angle_delta;
    point.curvature = a.curvature + u * (b.curvature - a.curvature);
    point.d_curvature = a.d_curvature + u * (b.d_curvature - a.d_curvature);
    if (!std::isfinite(point.v) || !std::isfinite(point.a) ||
        !std::isfinite(point.curvature)) return false;
  }
  return true;
}

bool EMPlanner::Plan() {
  last_error_.clear();
  st_path_.clear();
  speed_init_ = {};
  dp_speed_alg_ = DpSpeed{};
  dp_path_alg_ = FrenetDpPath{};
  try {
    if (!std::isfinite(start_point_.v) || !std::isfinite(start_point_.a) ||
        !std::isfinite(start_point_.global_angle) || start_point_.v < 0)
      return Fail("Invalid or reverse ego state");
    const CartesianMotion motion = has_motion_ ? motion_ : BodyAlignedMotion(start_point_);
    auto reference = referenceLine_;
    if (!ComputePathProfile(reference)) return Fail("Invalid reference path");
    const auto initial = ProjectInitialState(start_point_, motion, reference);
    if (initial.frenet.s_d < -1e-8) return Fail("Reverse motion is unsupported");
    for (auto& p : reference) p.frenet_info.s -= initial.frenet.s;
    TrajectoryPoint path_start = start_point_;
    path_start.frenet_info = initial.frenet;
    path_start.frenet_info.s = 0;

    DpPathConfig dp_config;
    dp_config.w_cost_obs = 1e6;
    dp_config.w_cost_dl = 300;
    dp_config.w_cost_ddl = 2000;
    dp_config.w_cost_dddl = 10000;
    dp_config.w_cost_ref = 20;
    dp_config.rows = 9;
    dp_config.cols = 10;
    dp_config.sample_s = 10;
    dp_config.sample_l = 1;
    dp_config.ds = 0.1;
    const double remaining = reference.back().frenet_info.s;
    if (remaining < dp_config.ds) return Fail("Insufficient reference path ahead");
    if (remaining < dp_config.cols * dp_config.sample_s) {
      // The path QP assumes a uniform ds, including the final interval.
      const double usable = std::floor(remaining / dp_config.ds) * dp_config.ds;
      dp_config.cols = std::max(1, static_cast<int>(usable / dp_config.sample_s));
      dp_config.sample_s = usable / dp_config.cols;
    }
    std::vector<TrajectoryPoint> path_obstacles;
    for (const auto& obstacle : obs_) {
      auto point = obstacle.traj_p;
      CartesianToFrenet(point, reference);
      path_obstacles.push_back(point);
    }
    dp_path_alg_.frenetDpPath(path_obstacles, path_start, dp_config, dp_path_);
    dp_path_alg_.trajectoryInterp(dp_path_, dp_config);
    FrenetToCartesian(dp_path_, reference);
    dp_path_alg_.getCovexBound(dp_path_, path_obstacles, dp_config);

    PiecewiseJerkPathProblem sl_qp(
        dp_path_alg_.ub_, dp_path_alg_.lb_, dp_config.ds,
        {path_start.frenet_info.l, path_start.frenet_info.l_ds,
         path_start.frenet_info.l_dds});
    qp_path_ = dp_path_;
    if (!sl_qp.Optimize(qp_path_)) return Fail("Path QP failed");
    FrenetToCartesian(qp_path_, reference);
    if (!ComputePathProfile(qp_path_)) return Fail("Path profiling failed");

    const auto speed = ProjectInitialState(start_point_, motion, qp_path_);
    if (std::hypot(start_point_.xg - speed.projection_x,
                   start_point_.yg - speed.projection_y) > 0.05 ||
        std::abs(speed.frenet.l_d) > 0.1)
      return Fail("Final path does not match the current ego state");
    for (auto& p : qp_path_) p.frenet_info.s -= speed.frenet.s;
    speed_init_ = {0.0, speed.frenet.s_d, speed.frenet.s_dd};
    if (speed_init_[1] < -1e-8) return Fail("Reverse speed on final path");
    TrajectoryPoint speed_start{};
    speed_start.frenet_info.s = speed_init_[0];
    speed_start.frenet_info.s_d = speed_start.v = speed_init_[1];
    speed_start.frenet_info.s_dd = speed_start.a = speed_init_[2];
    speed_start.t = 0.0;

    DpSpeedConfig speed_config;
    speed_config.rows = 100;
    speed_config.cols = 8;
    speed_config.ref_v = 20;
    speed_config.w_cost_obs = 10;
    speed_config.w_cost_ref_v = 10;
    speed_config.w_cost_a = 50;
    speed_config.dt = 0.1;
    dp_speed_alg_.s_max_ = qp_path_.back().frenet_info.s;
    auto speed_obstacles = obs_;
    dp_speed_alg_.getObsStByCartesian(speed_obstacles, qp_path_);
    dp_speed_alg_.frenetDpSpeed(speed_start, speed_config, dp_speed_);
    dp_speed_alg_.trajectoryInterp(dp_speed_, speed_config);
    dp_speed_alg_.getCovexBound(dp_speed_);

    PiecewiseJerkSpeedProblem st_qp(dp_speed_alg_.ub_, dp_speed_alg_.lb_,
                                  speed_config.dt, speed_init_);
    qp_speed_ = dp_speed_;
    if (!st_qp.Optimize(qp_speed_)) return Fail("Speed QP failed");
    st_path_ = qp_speed_;
    if (!mergeTrajectory(qp_path_, st_path_)) return Fail("Trajectory merge failed");
    const auto& first = st_path_.front();
    if (std::hypot(first.xg - start_point_.xg, first.yg - start_point_.yg) > 0.05 ||
        std::abs(std::atan2(std::sin(first.global_angle - start_point_.global_angle),
                           std::cos(first.global_angle - start_point_.global_angle))) > 0.05)
      return Fail("Output trajectory has an initial position/orientation jump");
    return true;
  } catch (const std::exception& error) {
    return Fail(error.what());
  }
}
