#include "speed_initial_state.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

CartesianMotion BodyAlignedMotion(const TrajectoryPoint& point) {
  const double c = std::cos(point.global_angle);
  const double s = std::sin(point.global_angle);
  const double normal_acceleration = point.v * point.v * point.curvature;
  return {point.v * c, point.v * s,
          point.a * c - normal_acceleration * s,
          point.a * s + normal_acceleration * c};
}

PathInitialState ProjectInitialState(
    const TrajectoryPoint& point, const CartesianMotion& motion,
    const std::vector<TrajectoryPoint>& path) {
  for (double x : {point.xg, point.yg, motion.vx, motion.vy,
                   motion.ax, motion.ay}) {
    if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite ego state");
  }
  if (path.size() < 2) throw std::invalid_argument("Path needs two points");
  double best = std::numeric_limits<double>::infinity();
  std::size_t segment = 0;
  double alpha = 0.0;
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    const auto& a = path[i];
    const auto& b = path[i + 1];
    for (double x : {a.xg, a.yg, b.xg, b.yg, a.global_angle,
                     b.global_angle, a.curvature, b.curvature,
                     a.d_curvature, b.d_curvature,
                     a.frenet_info.s, b.frenet_info.s}) {
      if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite path");
    }
    const double dx = b.xg - a.xg, dy = b.yg - a.yg;
    const double norm2 = dx * dx + dy * dy;
    if (norm2 <= 1e-16 || b.frenet_info.s <= a.frenet_info.s)
      throw std::invalid_argument("Path must have distinct, ordered points");
    const double u = std::max(0.0, std::min(1.0,
        ((point.xg - a.xg) * dx + (point.yg - a.yg) * dy) / norm2));
    const double ex = point.xg - (a.xg + u * dx);
    const double ey = point.yg - (a.yg + u * dy);
    if (ex * ex + ey * ey < best) {
      best = ex * ex + ey * ey;
      segment = i;
      alpha = u;
    }
  }
  const auto& a = path[segment];
  const auto& b = path[segment + 1];
  const auto lerp = [alpha](double x, double y) { return x + alpha * (y - x); };
  const double angle_delta = std::atan2(std::sin(b.global_angle - a.global_angle),
                                      std::cos(b.global_angle - a.global_angle));
  const double theta = a.global_angle + alpha * angle_delta;
  const double c = std::cos(theta), s = std::sin(theta);
  const double kappa = lerp(a.curvature, b.curvature);
  const double kappa_s = lerp(a.d_curvature, b.d_curvature);
  PathInitialState result;
  result.projection_x = lerp(a.xg, b.xg);
  result.projection_y = lerp(a.yg, b.yg);
  const double ex = point.xg - result.projection_x;
  const double ey = point.yg - result.projection_y;
  // A clamped endpoint must not silently discard a longitudinal position error.
  if ((segment == 0 && alpha == 0.0) ||
      (segment + 2 == path.size() && alpha == 1.0)) {
    if (std::abs(ex * c + ey * s) > 1e-3)
      throw std::invalid_argument("Ego lies outside the path's station range");
  }
  auto& f = result.frenet;
  f.s = lerp(a.frenet_info.s, b.frenet_info.s);
  f.l = -ex * s + ey * c;
  const double denominator = 1.0 - kappa * f.l;
  if (denominator <= 1e-6)
    throw std::invalid_argument("Singular or reversed Frenet projection");
  f.s_d = (motion.vx * c + motion.vy * s) / denominator;
  f.l_d = -motion.vx * s + motion.vy * c;
  f.s_dd = (motion.ax * c + motion.ay * s +
            kappa_s * f.l * f.s_d * f.s_d +
            2.0 * kappa * f.l_d * f.s_d) / denominator;
  f.l_dd = -motion.ax * s + motion.ay * c -
           kappa * denominator * f.s_d * f.s_d;
  if (std::abs(f.s_d) > 1e-8) {
    f.l_ds = f.l_d / f.s_d;
    f.l_dds = (f.l_dd - f.l_ds * f.s_dd) / (f.s_d * f.s_d);
  }
  for (double x : {f.s, f.l, f.s_d, f.s_dd, f.l_d, f.l_dd, f.l_ds, f.l_dds})
    if (!std::isfinite(x)) throw std::invalid_argument("Invalid projected state");
  return result;
}
