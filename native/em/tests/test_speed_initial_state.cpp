#include "em_planner.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
int checks = 0;
void Require(bool condition, const char* message) {
  ++checks;
  if (!condition) throw std::runtime_error(message);
}
void Near(double actual, double expected, double tolerance, const char* message) {
  Require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}
std::vector<TrajectoryPoint> StraightPath() {
  std::vector<TrajectoryPoint> path;
  for (int i = 0; i <= 300; ++i) {
    TrajectoryPoint p{}; p.xg = i; path.push_back(p);
  }
  Require(ComputePathProfile(path), "Profile straight path");
  return path;
}

void TestProjection() {
  auto path = StraightPath();
  TrajectoryPoint ego{}; ego.xg = 12.5; ego.yg = 1;
  // Body yaw intentionally differs: vectors must be used directly.
  ego.global_angle = 1.;
  const auto state = ProjectInitialState(ego, {14., 2., -1., 3.}, path);
  Near(state.frenet.s, 12.5, 1e-10, "Projection station");
  Near(state.frenet.l, 1., 1e-10, "Projection offset");
  Near(state.frenet.s_d, 14., 1e-10, "World-frame longitudinal velocity");
  Near(state.frenet.l_d, 2., 1e-10, "World-frame lateral velocity");
  Near(state.frenet.s_dd, -1., 1e-10, "World-frame longitudinal acceleration");
  Near(state.frenet.l_dd, 3., 1e-10, "World-frame lateral acceleration");
  for (auto& p : path) { p.curvature = .05; p.d_curvature = 0; }
  ego.yg = 2.;
  // D=.9, s_dot=10, d_dot=1, s_ddot=1, d_ddot=0.
  const auto curved = ProjectInitialState(ego, {9., 1., -.1, 4.5}, path);
  Near(curved.frenet.s_d, 10., 1e-10, "Curvature/offset velocity transform");
  Near(curved.frenet.s_dd, 1., 1e-10, "Curvature/lateral velocity acceleration transform");
  bool rejected = false;
  ego.yg = 20.;
  try { ProjectInitialState(ego, {1., 0., 0., 0.}, path); }
  catch (const std::invalid_argument&) { rejected = true; }
  Require(rejected, "Reject singular Frenet transform");
  Near(FindFrenetProjPoint(path, 300.).xg, 300., 1e-10, "Exact last station");
}

template <typename Problem>
void TestHessian(Problem& problem, double expected_cost) {
  std::vector<c_float> values; std::vector<c_int> rows, columns;
  problem.CalculateKernel(&values, &rows, &columns);
  const int n = static_cast<int>(problem.num_of_knots_);
  Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(3*n, 3*n);
  for (int col = 0; col < 3*n; ++col) {
    for (c_int j = columns[col]; j < columns[col+1]; ++j) {
      Require(rows[j] <= col, "Hessian must be stored upper triangular");
      matrix(rows[j], col) = matrix(col, rows[j]) = values[j];
    }
  }
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(matrix);
  Require(eig.eigenvalues().minCoeff() >= -1e-7, "Hessian positive semidefinite");
  Eigen::VectorXd constant = Eigen::VectorXd::Zero(3*n);
  constant.tail(n).setOnes();
  Near(.5 * constant.dot(matrix * constant), expected_cost, 1e-6,
       "Constant second derivative must have zero jerk contribution");
}

void TestSpeedQP(double v0, double a0) {
  const std::size_t n = 41;
  const double dt = .1;
  std::vector<double> upper(n, 100.), lower(n, 0.);
  PiecewiseJerkSpeedProblem problem(upper, lower, dt, {0., v0, a0});
  std::vector<TrajectoryPoint> trajectory(n);
  for (std::size_t i = 0; i < n; ++i) trajectory[i].frenet_info.s = v0 * dt * i;
  Require(problem.Optimize(trajectory), "Nonzero-initial-state speed QP must solve");
  Near(trajectory.front().v, v0, 1e-3, "QP preserves initial speed");
  Near(trajectory.front().a, a0, 1e-3, "QP preserves initial acceleration");
  for (std::size_t i = 0; i < n; ++i) {
    Near(trajectory[i].v, problem.dx_[i], 1e-12, "Speed output writeback");
    Near(trajectory[i].a, problem.ddx_[i], 1e-12, "Acceleration output writeback");
    Near(trajectory[i].t, i * dt, 1e-12, "Relative time grid");
    if (i > 0) {
      const auto& p = trajectory[i-1]; const auto& q = trajectory[i];
      Near(q.v, p.v + .5 * (p.a + q.a) * dt, 1e-3, "Velocity continuity");
      Near(q.frenet_info.s, p.frenet_info.s + p.v * dt +
           (p.a/3 + q.a/6) * dt*dt, 1e-3, "Position continuity");
      Require(std::abs(q.a-p.a)/dt <= 4.001, "Jerk bound");
    }
  }
  PiecewiseJerkSpeedProblem impossible(upper, lower, dt, {0., v0, 10.});
  Require(!impossible.Optimize(trajectory) && trajectory.empty(),
          "Infeasible initial acceleration must fail without stale output");
  // Valid initial bounds but no future room to move: exercise solver failure,
  // rather than only the early input-bound check above.
  PiecewiseJerkSpeedProblem blocked(lower, lower, dt, {0., v0, a0});
  trajectory.resize(n);
  Require(!blocked.Optimize(trajectory) && trajectory.empty(),
          "Infeasible future corridor must fail without stale output");
}

void TestPlanner(double v0, std::vector<TrajectoryPoint> route,
                 TrajectoryPoint ego, CartesianMotion motion) {
  EMPlanner planner(ego, route, {});
  planner.UpdateState(ego, motion, {});
  const bool first_ok = planner.Plan();
  Require(first_ok, ("Planner failed: " + planner.last_error()).c_str());
  Near(planner.speed_initial_state()[1], v0, 1e-3, "Shared projected initial speed");
  Near(planner.dp_speed_.front().v, planner.speed_initial_state()[1], 1e-10,
       "DP and QP share one initial state");
  Near(planner.dp_speed_.front().a, planner.speed_initial_state()[2], 1e-10,
       "DP and QP share one initial acceleration");
  Near(planner.st_path_.front().v, v0, 1e-3, "Merged initial speed");
  Near(planner.st_path_.front().global_angle, ego.global_angle, .05,
       "Merged heading matches actual initial heading");
  std::cout << std::setprecision(15) << "INITIAL_STATE input_v=" << v0
            << " dp_v=" << planner.dp_speed_.front().v
            << " qp_v=" << planner.st_path_.front().v
            << " qp_a=" << planner.st_path_.front().a
            << " points=" << planner.st_path_.size() << '\n';
  // A synthetic feedback update deliberately differs from the previous plan.
  const double c = std::cos(ego.global_angle), s = std::sin(ego.global_angle);
  ego.xg += 2*c; ego.yg += 2*s; ego.v = 13.; ego.a = -.5;
  planner.UpdateState(ego, {13*c, 13*s, -.5*c, -.5*s}, {});
  const bool replan_ok = planner.Plan();
  Require(replan_ok, ("Replan failed: " + planner.last_error()).c_str());
  Near(planner.st_path_.front().v, 13., 1e-3, "Replan uses new feedback speed");
  Near(planner.st_path_.front().a, -.5, 1e-3, "Replan uses new feedback acceleration");
  Near(planner.dp_speed_.front().a, planner.speed_initial_state()[2], 1e-10,
       "DP preserves updated initial acceleration");
  std::cout << "UPDATED_STATE input_v=13 input_a=-0.5 qp_v="
            << planner.st_path_.front().v << " qp_a="
            << planner.st_path_.front().a << '\n';
  ego.v = std::numeric_limits<double>::quiet_NaN();
  planner.UpdateState(ego, {13*c, 13*s, 0, 0}, {});
  Require(!planner.Plan() && planner.st_path_.empty() && !planner.last_error().empty(),
          "Invalid feedback clears old trajectory and exposes failure");
}

void TestCycleReset() {
  DpSpeed speed;
  auto path = StraightPath();
  speed.obs_st_.push_back(obsST{});
  std::vector<Obstacle> none;
  speed.getObsStByCartesian(none, path);
  Require(speed.obs_st_.empty(), "ST obstacles reset each cycle");
  speed.s_max_ = 10.;
  std::vector<TrajectoryPoint> samples(3);
  speed.getCovexBound(samples);
  speed.ub_[1] = 2.; speed.lb_[1] = 1.;
  speed.getCovexBound(samples);
  Near(speed.ub_[1], 10., 0., "Reset speed upper bounds");
  Near(speed.lb_[1], 0., 0., "Reset speed lower bounds");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const double v0 = argc > 1 ? std::stod(argv[1]) : 14.223712220973656;
    TestProjection();
    std::vector<double> up(3, 100.), low(3, -100.);
    PiecewiseJerkSpeedProblem speed(up, low, .1, {0., 0., 0.});
    PiecewiseJerkPathProblem path(up, low, .1, {0., 0., 0.});
    TestHessian(speed, 4.);
    TestHessian(path, 460.);
    TestSpeedQP(v0, 0.);
    TestSpeedQP(8., 1.2);
    TestCycleReset();
    TrajectoryPoint ego{}; ego.xg = 10.; ego.v = v0;
    TestPlanner(v0, StraightPath(), ego, {v0, 0, 0, 0});
    // Optional real reconstruction + frozen XY route fixture, generated outside
    // this binary. Backgrounds are intentionally absent: this is an initial-state
    // regression, not an accident-avoidance experiment.
    if (argc > 2) {
      std::ifstream fixture(argv[2]);
      CartesianMotion motion{}; std::size_t count = 0;
      Require(bool(fixture >> ego.xg >> ego.yg >> ego.global_angle >>
              motion.vx >> motion.vy >> motion.ax >> motion.ay >> count), "Read fixture");
      ego.v = std::hypot(motion.vx, motion.vy); ego.a = 0.;
      std::vector<TrajectoryPoint> route(count);
      for (auto& p : route) Require(bool(fixture >> p.xg >> p.yg), "Read route XY");
      TestPlanner(ego.v, route, ego, motion);
    }
    std::cout << "REGRESSION_PASSED checks=" << checks << " initial_speed=" << v0 << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "REGRESSION_FAILED checks=" << checks << ": " << error.what() << '\n';
    return 1;
  }
}
