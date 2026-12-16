/*
 * @Author: dongtaihong 2396203400@qq.com
 * @Date: 2024-06-16 23:12:51
 * @LastEditTime: 2024-06-24 20:48:57
 * @FilePath: /AlgExper/common/cartesian_frenet_conversion.cc
 * @Description:
 */
#include "cartesian_frenet_conversion.h"

#include <iostream>
#include <algorithm>
#include <stdexcept>

void FrenetToCartesian(std::vector<TrajectoryPoint>& frenet_path,
                       std::vector<TrajectoryPoint>& ref_cartesian_path) {
  if (frenet_path.empty() || ref_cartesian_path.size() < 2)
    throw std::invalid_argument("Cannot convert an empty path");
  TrajectoryPoint proj_site;
  for (unsigned int iter_frenet = 0; iter_frenet < frenet_path.size();
       ++iter_frenet) {
    //根据s匹配最近的参考点
    proj_site = FindFrenetProjPoint(ref_cartesian_path,
                                    frenet_path[iter_frenet].frenet_info.s);

    FrenetToCartesian(proj_site.length, proj_site.xg, proj_site.yg,
                      proj_site.global_angle,
                      frenet_path[iter_frenet].frenet_info.s,
                      frenet_path[iter_frenet].frenet_info.l,
                      frenet_path[iter_frenet].xg, frenet_path[iter_frenet].yg);
  }
  std::cout << "proj_site xg: " << proj_site.xg << " yg: " << proj_site.yg
            << " s: " << frenet_path.back().frenet_info.s << " s_ref: "
            << ref_cartesian_path[ref_cartesian_path.size() - 2].frenet_info.s
            << " s_ref2: " << ref_cartesian_path.back().frenet_info.s
            << std::endl;
}

//不完整，仅sl，配合ComputePathProfile可以得到完整的笛卡尔坐标
void FrenetToCartesian(const double& rs, const double& rx, const double& ry,
                       const double& rtheta, const double& s_condition,
                       const double& d_condition, double& x, double& y) {
  const double cos_theta_r = std::cos(rtheta);
  const double sin_theta_r = std::sin(rtheta);

  x = rx - sin_theta_r * d_condition;
  y = ry + cos_theta_r * d_condition;
}

TrajectoryPoint FindFrenetProjPoint(
    const std::vector<TrajectoryPoint>& ref_cartesian_path, const double& s) {
  if (ref_cartesian_path.empty() || !std::isfinite(s))
    throw std::invalid_argument("Invalid station query");
  if (s <= ref_cartesian_path.front().frenet_info.s) return ref_cartesian_path.front();
  if (s >= ref_cartesian_path.back().frenet_info.s) return ref_cartesian_path.back();
  const auto right = std::lower_bound(ref_cartesian_path.begin(), ref_cartesian_path.end(), s,
      [](const TrajectoryPoint& p, double value) { return p.frenet_info.s < value; });
  const auto& a = *(right - 1);
  const auto& b = *right;
  const double ds = b.frenet_info.s - a.frenet_info.s;
  if (!(ds > 0)) throw std::invalid_argument("Non-increasing path station");
  const double u = (s - a.frenet_info.s) / ds;
  TrajectoryPoint p{};
  p.frenet_info.s = s;
  p.xg = a.xg + u * (b.xg - a.xg);
  p.yg = a.yg + u * (b.yg - a.yg);
  p.length = a.length + u * (b.length - a.length);
  p.global_angle = a.global_angle + u * std::atan2(
      std::sin(b.global_angle - a.global_angle), std::cos(b.global_angle - a.global_angle));
  p.curvature = a.curvature + u * (b.curvature - a.curvature);
  p.d_curvature = a.d_curvature + u * (b.d_curvature - a.d_curvature);
  return p;
}

void CartesianToFrenet(std::vector<TrajectoryPoint>& cartesian_path,
                       std::vector<TrajectoryPoint>& ref_cartesian_path) {
  for (auto& point : cartesian_path) {
    CartesianToFrenet(point, ref_cartesian_path);
  }
}

void CartesianToFrenet(TrajectoryPoint& cardesian_point,
                       std::vector<TrajectoryPoint>& ref_cartesian_path) {
  int match_index = getMatchPoint(cardesian_point, ref_cartesian_path);
  TrajectoryPoint proj_point;
  getProjectPoint(cardesian_point, ref_cartesian_path[match_index], proj_point);
  CartesianToFrenet(cardesian_point, proj_point);
}

void CartesianToFrenet(TrajectoryPoint& cardesian_point,
                       const TrajectoryPoint& project_point) {
  Eigen::Vector2d r_h = {cardesian_point.xg, cardesian_point.yg};
  Eigen::Vector2d r_r = {project_point.xg, project_point.yg};
  Eigen::Vector2d tao_r = {cos(project_point.global_angle),
                           sin(project_point.global_angle)};
  Eigen::Vector2d n_r = {-sin(project_point.global_angle),
                         cos(project_point.global_angle)};
  Eigen::Vector2d n_h = {-sin(cardesian_point.global_angle),
                         cos(cardesian_point.global_angle)};

  cardesian_point.frenet_info.s = project_point.frenet_info.s;
  cardesian_point.frenet_info.l = (r_h - r_r).dot(n_r);

  // TODO: 这里的vx,vy是全局坐标系下的，还是车辆坐标系下的？
  Eigen::Vector2d v = {cardesian_point.v * cos(cardesian_point.global_angle),
                       cardesian_point.v * sin(cardesian_point.global_angle)};
  cardesian_point.frenet_info.l_d = v.dot(n_r);
  std::cout << "cardesian2Frenet: v" << cardesian_point.v << "----"
            << cardesian_point.frenet_info.l_d << std::endl;
  cardesian_point.frenet_info.s_d =
      (1 / (1 - cardesian_point.frenet_info.l * project_point.curvature)) *
      v.dot(tao_r);
  if (fabs(cardesian_point.frenet_info.s_d) < 1e-8) {
    cardesian_point.frenet_info.l_ds = 0;
  } else {
    cardesian_point.frenet_info.l_ds =
        cardesian_point.frenet_info.l_d / cardesian_point.frenet_info.s_d;
  }

  Eigen::Vector2d a = {cardesian_point.a * cos(cardesian_point.global_angle),
                       cardesian_point.a * sin(cardesian_point.global_angle)};

  cardesian_point.frenet_info.l_dd =
      a.dot(n_r) -
      project_point.curvature *
          (1 - project_point.curvature * cardesian_point.frenet_info.l) *
          pow(cardesian_point.frenet_info.s_d, 2);
  // because d_k/ds is small, use 0 replace
  cardesian_point.frenet_info.s_dd =
      (1 / (1 - cardesian_point.frenet_info.l * project_point.curvature)) *
      (a.dot(tao_r) + 2 * project_point.curvature *
                          cardesian_point.frenet_info.l_ds *
                          pow(cardesian_point.frenet_info.s_d, 2));
  if (fabs(cardesian_point.frenet_info.s_d) < 1e-8) {
    cardesian_point.frenet_info.l_dds = 0;
  } else {
    cardesian_point.frenet_info.l_dds =
        (1 / pow(cardesian_point.frenet_info.s_d, 2)) *
        (cardesian_point.frenet_info.l_dd -
         cardesian_point.frenet_info.l_ds * cardesian_point.frenet_info.s_dd);
  }
}

int getMatchPoint(TrajectoryPoint hostPoint,
                  const std::vector<TrajectoryPoint>& vecTraj) {
  std::vector<double> distVec;
  for (int i = 0; i < vecTraj.size() - 1; ++i) {
    double tempDist = pow(hostPoint.xg - vecTraj.at(i).xg, 2) +
                      pow(hostPoint.yg - vecTraj.at(i).yg, 2);
    distVec.push_back(tempDist);
  }
  auto itr = std::min_element(distVec.begin(), distVec.end());
  return static_cast<int>(std::distance(distVec.begin(), itr));
}

void getProjectPoint(TrajectoryPoint hostPoint, TrajectoryPoint& matchPoint,
                     TrajectoryPoint& projectPoint) {
  Eigen::Vector2d hostPos = {hostPoint.xg, hostPoint.yg},
                  matchPointPos = {matchPoint.xg, matchPoint.yg};
  Eigen::Vector2d d = hostPos - matchPointPos;
  Eigen::Vector2d tao = {cos(matchPoint.global_angle),
                         sin(matchPoint.global_angle)};
  Eigen::Vector2d projectPose = matchPointPos + tao * (d.transpose() * tao);
  projectPoint.curvature = matchPoint.curvature;
  projectPoint.global_angle =
      matchPoint.global_angle +
      matchPoint.curvature * static_cast<double>((d.transpose() * tao));
  projectPoint.xg = projectPose[0];
  projectPoint.yg = projectPose[1];

  // s有方向的概念
  Eigen::Vector2d dir = {projectPoint.xg - matchPoint.xg,
                         projectPoint.yg - matchPoint.yg};
  double s_temp = std::sqrt(pow(projectPoint.xg - matchPoint.xg, 2) +
                            pow(projectPoint.yg - matchPoint.yg, 2));
  projectPoint.frenet_info.s = dir.dot(tao) > 0
                                   ? matchPoint.frenet_info.s + s_temp
                                   : matchPoint.frenet_info.s - s_temp;
}

void updateRefLineS(TrajectoryPoint& start_point,
                    std::vector<TrajectoryPoint>& ref_path) {
  int match_index = getMatchPoint(start_point, ref_path);
  TrajectoryPoint proj_point;
  getProjectPoint(start_point, ref_path[match_index], proj_point);
  for (auto& p : ref_path) {
    p.frenet_info.s -= proj_point.frenet_info.s;
  }
}
