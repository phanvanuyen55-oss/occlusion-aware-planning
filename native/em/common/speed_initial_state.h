#pragma once

#include <array>
#include <vector>

#include "data_struct.h"

// World-frame vectors at the same reference point as TrajectoryPoint::xg/yg.
// These are independent of the body's orientation (e.g. for reconstructed data).
struct CartesianMotion {
  double vx;
  double vy;
  double ax;
  double ay;
};

struct PathInitialState {
  FrenetPoint frenet{};
  double projection_x = 0.0;
  double projection_y = 0.0;
};

// Compatibility for callers that only supply body-aligned v/a and curvature.
CartesianMotion BodyAlignedMotion(const TrajectoryPoint& point);

// Requires a profiled path with strictly increasing frenet_info.s.
// Throws on invalid geometry, nonfinite data, or a singular Frenet projection.
PathInitialState ProjectInitialState(
    const TrajectoryPoint& point, const CartesianMotion& motion,
    const std::vector<TrajectoryPoint>& path);
