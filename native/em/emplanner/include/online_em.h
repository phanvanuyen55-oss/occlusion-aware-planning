#pragma once
#include "em_planner.h"

// Explicit scene inputs. No scenario reader or hidden-background state exists
// in this class: dynamic inputs are causal prediction occupancies from a sensor.
struct RoadBoundSample { double s, lower, upper; };
struct SpeedLimitSample { double s, speed; };
struct OnlineEMOptions {
  double reference_speed = 20, maximum_speed = 22;
  double minimum_acceleration = -5, maximum_acceleration = 3, maximum_jerk = 5;
  double path_step = .2, path_horizon = 150, speed_step = .1;
  int beam_width = 1200;
};

class OnlineEM {
 public:
  OnlineEM(std::vector<TrajectoryPoint> reference,
           std::vector<RoadBoundSample> road, OnlineEMOptions options = {});
  bool PlanPath(const TrajectoryPoint& ego, const CartesianMotion& motion);
  bool PlanSpeed(double horizon, const std::vector<SpeedLimitSample>& limits,
                 const std::vector<obsST>& occupancy);
  const std::string& error() const { return error_; }
  std::vector<TrajectoryPoint> path, trajectory, dp_speed;
  std::array<double, 3> initial{};
  double reference_origin = 0;
 private:
  bool Fail(const std::string& message);
  std::vector<TrajectoryPoint> reference_;
  std::vector<RoadBoundSample> road_;
  OnlineEMOptions options_;
  std::string error_;
};
