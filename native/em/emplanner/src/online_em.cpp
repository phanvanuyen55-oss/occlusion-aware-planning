#include "online_em.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

namespace {
class QuietPathProblem : public PiecewiseJerkPathProblem {
 public:
  using PiecewiseJerkPathProblem::PiecewiseJerkPathProblem;
  OSQPSettings* SolverDefaultSettings() override {
    auto* s = PiecewiseJerkPathProblem::SolverDefaultSettings();
    s->verbose = false; s->eps_abs = 1e-6; s->eps_rel = 1e-6;
    return s;
  }
};
RoadBoundSample BoundAt(const std::vector<RoadBoundSample>& samples, double s) {
  auto r = std::lower_bound(samples.begin(), samples.end(), s,
      [](const auto& p, double value) { return p.s < value; });
  if (r == samples.begin()) return *r;
  if (r == samples.end()) return samples.back();
  const auto& a = *(r-1); const auto& b = *r;
  // Conservative intersection avoids opening a false gap between sections.
  return {s, std::max(a.lower,b.lower), std::min(a.upper,b.upper)};
}
double LimitAt(const std::vector<SpeedLimitSample>& samples, double s) {
  auto r = std::lower_bound(samples.begin(), samples.end(), s,
      [](const auto& p, double value) { return p.s < value; });
  if (r == samples.begin()) return r->speed;
  if (r == samples.end()) return samples.back().speed;
  const auto& a = *(r-1);
  return a.speed+(r->speed-a.speed)*(s-a.s)/(r->s-a.s);
}
std::pair<double,double> RegionAt(const obsST& r, double t) {
  const double u = std::clamp((t-r.tmin)/(r.tmax-r.tmin),0.,1.);
  return {r.sLeftMin+u*(r.sRightMin-r.sLeftMin),
          r.sLeftMax+u*(r.sRightMax-r.sLeftMax)};
}
bool Occupied(double s, double t, const std::vector<obsST>& regions) {
  for (const auto& r : regions) if (t>=r.tmin-1e-8 && t<=r.tmax+1e-8) {
    const auto b=RegionAt(r,t);
    if (s>=b.first-1e-5 && s<=b.second+1e-5) return true;
  }
  return false;
}
struct Node { double s,v,a,cost; int parent; };
}

OnlineEM::OnlineEM(std::vector<TrajectoryPoint> reference,
                   std::vector<RoadBoundSample> road, OnlineEMOptions options)
    : reference_(std::move(reference)),road_(std::move(road)),options_(options) {
  if (!ComputePathProfile(reference_) || road_.size()<2)
    throw std::invalid_argument("Invalid map/reference input");
  for (std::size_t i=0;i<road_.size();++i)
    if (!std::isfinite(road_[i].s+road_[i].lower+road_[i].upper) ||
        (i && road_[i].s<=road_[i-1].s))
      throw std::invalid_argument("Invalid road samples");
}
bool OnlineEM::Fail(const std::string& message) {
  error_=message; trajectory.clear(); dp_speed.clear(); return false;
}
bool OnlineEM::PlanPath(const TrajectoryPoint& ego,const CartesianMotion& motion) {
  path.clear(); trajectory.clear(); dp_speed.clear(); error_.clear();
  try {
    auto ref=reference_;
    const auto f=ProjectInitialState(ego,motion,ref);
    reference_origin=f.frenet.s;
    if (f.frenet.s_d< -1e-6) return Fail("Reverse motion");
    for (auto& p:ref) p.frenet_info.s-=reference_origin;
    auto start=ego; start.frenet_info=f.frenet;start.frenet_info.s=0;
    const double length=std::floor(std::min(options_.path_horizon,
        ref.back().frenet_info.s)/options_.path_step)*options_.path_step;
    if (length<1.) return Fail("Reference exhausted");
    DpPathConfig c; c.rows=9;c.cols=std::max(1,int(length/10));
    c.sample_s=length/c.cols;c.sample_l=.5;c.ds=options_.path_step;
    c.w_cost_obs=1e6;c.w_cost_dl=300;c.w_cost_ddl=2000;
    c.w_cost_dddl=10000;c.w_cost_ref=20;
    FrenetDpPath dp;
    dp.frenetDpPath({},start,c,path);dp.trajectoryInterp(path,c);
    std::vector<double> lower,upper;
    for (const auto& p:path) {
      const auto b=BoundAt(road_,p.frenet_info.s+reference_origin);
      if (b.lower>b.upper) return Fail("Empty map corridor");
      lower.push_back(b.lower);upper.push_back(b.upper);
    }
    QuietPathProblem qp(upper,lower,c.ds,
        {f.frenet.l,f.frenet.l_ds,f.frenet.l_dds});
    qp.max_iter_=20000;
    if (!qp.Optimize(path)) return Fail("Path QP failed");
    FrenetToCartesian(path,ref);
    // Segment projection and interpolated reference heading can differ by a
    // millimetre on a curved polyline. Anchor the boundary to the ACTUAL input
    // position before reprofiling; never move the input ego onto the guide.
    if (std::hypot(path.front().xg-ego.xg,path.front().yg-ego.yg)>.02)
      return Fail("Path start position mismatch");
    path.front().xg=ego.xg;path.front().yg=ego.yg;
    if (!ComputePathProfile(path)) return Fail("Invalid path profile");
    const auto speed=ProjectInitialState(ego,motion,path);
    if (std::hypot(ego.xg-speed.projection_x,ego.yg-speed.projection_y)>.05 ||
        std::abs(speed.frenet.l_d)>.15) return Fail("Initial path mismatch");
    for (auto& p:path) p.frenet_info.s-=speed.frenet.s;
    initial={0.,speed.frenet.s_d,speed.frenet.s_dd};
    return true;
  } catch (const std::exception& e) {return Fail(e.what());}
}

bool OnlineEM::PlanSpeed(double horizon,const std::vector<SpeedLimitSample>& limits,
                         const std::vector<obsST>& occupancy) {
  trajectory.clear();dp_speed.clear();error_.clear();
  try {
    const double dt=options_.speed_step, coarse=2*dt;
    const int steps=int(std::floor(horizon/coarse+1e-8));
    if (path.size()<2 || limits.size()<2 || steps<1) return Fail("Invalid speed window");
    for (std::size_t i=0;i<limits.size();++i)
      if (!std::isfinite(limits[i].s+limits[i].speed) || limits[i].speed<0 ||
          (i && limits[i].s<=limits[i-1].s)) return Fail("Invalid speed limit");
    for (const auto& o:occupancy)
      if (!std::isfinite(o.tmin+o.tmax+o.sLeftMin+o.sLeftMax+o.sRightMin+o.sRightMax) ||
          o.tmax<=o.tmin || o.sLeftMin>o.sLeftMax || o.sRightMin>o.sRightMax)
        return Fail("Invalid occupancy");
    if (initial[1]>LimitAt(limits,0)+.02)
      return Fail("Initial speed exceeds geometric limit");
    if (Occupied(0,0,occupancy)) return Fail("Initial state in observed occupancy");
    std::vector<std::vector<Node>> layers(1,{{0,initial[1],initial[2],0,-1}});
    const double jmax=options_.maximum_jerk;
    for (int k=1;k<=steps;++k) {
      std::map<std::tuple<int,int,int>,Node> merged;
      const auto& previous=layers.back();
      for (int parent=0;parent<int(previous.size());++parent) {
        const auto& n=previous[parent];
        std::vector<double> actions;
        for (int j=-4;j<=4;++j) actions.push_back(n.a+j*jmax*coarse/4.);
        actions.push_back(0.);actions.push_back(-2*n.v/coarse-n.a);
        for (double a:actions) {
          if (a<options_.minimum_acceleration-1e-9 || a>options_.maximum_acceleration+1e-9 ||
              std::abs(a-n.a)>jmax*coarse+1e-9) continue;
          const double jerk=(a-n.a)/coarse;
          bool valid=true;double s=0,v=0;
          for (int sub=1;sub<=4;++sub) {
            const double u=coarse*sub/4.;
            s=n.s+n.v*u+.5*n.a*u*u+jerk*u*u*u/6.;
            v=n.v+n.a*u+.5*jerk*u*u;
            if (v< -1e-7 || s>path.back().frenet_info.s ||
                v>LimitAt(limits,s)+1e-6 || Occupied(s,(k-1)*coarse+u,occupancy)) {
              valid=false;break;
            }
          }
          if (!valid) continue;
          v=std::max(0.,v);
          const double target=std::min(options_.reference_speed,LimitAt(limits,s));
          const double cost=n.cost+coarse*(10*(v-target)*(v-target)+a*a+.5*jerk*jerk);
          const auto key=std::make_tuple(int(std::round(s/.2)),int(std::round(v/.2)),int(std::round(a/.25)));
          auto it=merged.find(key);
          if (it==merged.end() || cost<it->second.cost) merged[key]={s,v,a,cost,parent};
        }
      }
      if (merged.empty()) return Fail("Speed DP has no feasible continuation");
      std::vector<Node> next; for (const auto& p:merged) next.push_back(p.second);
      std::sort(next.begin(),next.end(),[](const auto& a,const auto& b){return a.cost<b.cost;});
      if (int(next.size())>options_.beam_width) next.resize(options_.beam_width);
      layers.push_back(std::move(next));
    }
    std::vector<Node> selected(steps+1);int index=0;
    for (int k=steps;k>=0;--k) {selected[k]=layers[k][index];index=selected[k].parent;}
    for (int k=0;k<steps;++k) {
      const auto& a=selected[k];const double jerk=(selected[k+1].a-a.a)/coarse;
      for (int j=0;j<2;++j) {
        const double u=j*dt;TrajectoryPoint p{};p.t=k*coarse+u;
        p.frenet_info.s=a.s+a.v*u+.5*a.a*u*u+jerk*u*u*u/6.;
        p.v=a.v+a.a*u+.5*jerk*u*u;p.a=a.a+jerk*u;dp_speed.push_back(p);
      }
    }
    TrajectoryPoint last{};last.t=steps*coarse;last.frenet_info.s=selected.back().s;
    last.v=selected.back().v;last.a=selected.back().a;dp_speed.push_back(last);
    const std::size_t n=dp_speed.size();
    std::vector<double> lower(n,0),upper(n,path.back().frenet_info.s);
    for (std::size_t i=0;i<n;++i) for (const auto& r:occupancy)
      if (dp_speed[i].t>=r.tmin-1e-8 && dp_speed[i].t<=r.tmax+1e-8) {
        const auto b=RegionAt(r,dp_speed[i].t);
        if (dp_speed[i].frenet_info.s<b.first) upper[i]=std::min(upper[i],b.first-1e-4);
        else if (dp_speed[i].frenet_info.s>b.second) lower[i]=std::max(lower[i],b.second+1e-4);
        else return Fail("DP selected occupied station");
      }
    bool solved=false;
    // A speed cap depends on station. Shrink the DP trust region when a QP
    // solution fails the original nonlinear geometric/occupancy constraints.
    // All trials keep the same causal data, objective and physical limits.
    for (double trust : {.75,.1,.01,.001}) {
      PiecewiseJerkSpeedProblem qp(upper,lower,dt,initial);
      qp.max_iter_=20000;qp.dx_ref_=options_.reference_speed;
      qp.terminal_speed_ref_=last.v;qp.dddx_bound_={-jmax,jmax};
      for (std::size_t i=0;i<n;++i) {
        const double s=dp_speed[i].frenet_info.s, v=dp_speed[i].v;
        if (i) {qp.x_bounds_[i].first=std::max(qp.x_bounds_[i].first,s-trust);
                qp.x_bounds_[i].second=std::min(qp.x_bounds_[i].second,s+trust);}
        const double cap=std::min(options_.maximum_speed,LimitAt(limits,s));
        qp.dx_bounds_[i]={std::max(0.,v-trust),std::min(cap,v+trust)};
        if (!i) qp.dx_bounds_[i]={0,cap};
        qp.dx_ref_profile_.push_back(v);
        qp.ddx_bounds_[i]={options_.minimum_acceleration,options_.maximum_acceleration};
        // Preserve the hard initial state if projection roundoff puts it a few
        // micro-units outside the nominal acceleration interval.
        if (!i && initial[2]>=options_.minimum_acceleration-1e-5 &&
            initial[2]<=options_.maximum_acceleration+1e-5)
          qp.ddx_bounds_[i]={std::min(options_.minimum_acceleration,initial[2]),
                             std::max(options_.maximum_acceleration,initial[2])};
        if (qp.x_bounds_[i].first>qp.x_bounds_[i].second) return Fail("Empty speed corridor");
      }
      trajectory=dp_speed;
      if (!qp.Optimize(trajectory)) continue;
      solved=true;
      for (const auto& p:trajectory)
        if (p.v>LimitAt(limits,p.frenet_info.s)+1e-3 ||
            Occupied(p.frenet_info.s,p.t,occupancy)) {solved=false;break;}
      if (solved) break;
    }
    if (!solved) return Fail("Speed QP/trust-region validation failed");
    for (auto& p:trajectory) {
      if (p.v>LimitAt(limits,p.frenet_info.s)+1e-3 || Occupied(p.frenet_info.s,p.t,occupancy))
        return Fail("Smoothed speed violates occupancy/limit");
      const auto geometry=FindFrenetProjPoint(path,p.frenet_info.s);
      p.xg=geometry.xg;p.yg=geometry.yg;p.global_angle=geometry.global_angle;
      p.curvature=geometry.curvature;p.d_curvature=geometry.d_curvature;
    }
    return true;
  } catch (const std::exception& e) {return Fail(e.what());}
}
