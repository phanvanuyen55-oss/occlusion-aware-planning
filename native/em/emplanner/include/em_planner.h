/***
 * @Author: dongtaihong 2396203400@qq.com
 * @Date: 2024-06-24 00:25:24
 * @LastEditTime: 2024-06-24 00:25:24
 * @FilePath: /AlgExper/emplanner/include/em_planner.h
 * @Description:
 */
#pragma once
#include <array>
#include <string>
#include "../../common/discrete_points_math.h"
#include "../../common/speed_initial_state.h"
#include "sl_dp.h"
#include "sl_qp.h"
#include "st_dp.h"
#include "st_qp.h"

class EMPlanner {
 public:
  EMPlanner() = default;
  EMPlanner(TrajectoryPoint start_point,
            std::vector<TrajectoryPoint> referenceLine,
            std::vector<Obstacle> obs)
      : start_point_(start_point), referenceLine_(referenceLine), obs_(obs) {}
  ~EMPlanner() = default;

  bool mergeTrajectory(std::vector<TrajectoryPoint>& lat_path,
                       std::vector<TrajectoryPoint>& lon_path);
  bool Plan();

  // Call at each replanning anchor using actual execution feedback. Input
  // position, velocity and acceleration must share one geometric reference point.
  void UpdateState(const TrajectoryPoint& state, const CartesianMotion& motion,
                   const std::vector<Obstacle>& obstacles);
  const std::string& last_error() const { return last_error_; }
  const std::array<double, 3>& speed_initial_state() const { return speed_init_; }

  TrajectoryPoint start_point_;
  std::vector<TrajectoryPoint> referenceLine_;
  std::vector<Obstacle> obs_;
  std::vector<TrajectoryPoint> dp_path_;
  std::vector<TrajectoryPoint> qp_path_;
  std::vector<TrajectoryPoint> dp_speed_;
  std::vector<TrajectoryPoint> qp_speed_;
  std::vector<TrajectoryPoint> st_path_;

  FrenetDpPath dp_path_alg_;
  DpSpeed dp_speed_alg_;

 private:
  bool Fail(const std::string& message);
  bool has_motion_ = false;
  CartesianMotion motion_{};
  std::array<double, 3> speed_init_{};
  std::string last_error_;
};
