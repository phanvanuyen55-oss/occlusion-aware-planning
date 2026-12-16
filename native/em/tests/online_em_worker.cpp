#include "online_em.h"
#include <iomanip>
#include <memory>
#include <cmath>

// Line-delimited JSON replies on stdout; numeric requests on stdin. The process
// has no file-reader for the accident CSV, so future truth cannot be loaded here.
int main() {
  auto* output=std::cout.rdbuf();std::cout.rdbuf(std::cerr.rdbuf());
  std::ostream reply(output);reply<<std::setprecision(17);
  std::unique_ptr<OnlineEM> planner;std::string command;
  while (std::cin>>command) {
    try {
      bool ok=false;
      if (command=="INIT" || command=="INIT_OPTIONS") {
        std::size_t n,m;std::cin>>n>>m;
        OnlineEMOptions options;
        if(command=="INIT_OPTIONS")std::cin>>options.reference_speed>>options.maximum_speed;
        if(!std::isfinite(options.reference_speed) || !std::isfinite(options.maximum_speed) ||
            options.reference_speed<=0 || options.reference_speed>options.maximum_speed)
          throw std::invalid_argument("Invalid reference/physical speed options");
        std::vector<TrajectoryPoint> ref(n);std::vector<RoadBoundSample> road(m);
        for (auto& p:ref) std::cin>>p.xg>>p.yg;
        for (auto& p:road) std::cin>>p.s>>p.lower>>p.upper;
        planner=std::make_unique<OnlineEM>(ref,road,options);
        reply<<"{\"ok\":true,\"reference_speed_mps\":"<<options.reference_speed
             <<",\"maximum_speed_mps\":"<<options.maximum_speed<<"}\n";
      } else if (command=="PATH" && planner) {
        TrajectoryPoint e{};CartesianMotion v{};
        std::cin>>e.xg>>e.yg>>e.global_angle>>e.v>>e.a>>e.curvature>>v.vx>>v.vy>>v.ax>>v.ay;
        ok=planner->PlanPath(e,v);
        reply<<"{\"ok\":"<<(ok?"true":"false")<<",\"error\":"<<std::quoted(planner->error());
        reply<<",\"origin\":"<<planner->reference_origin<<",\"initial\":[";
        for (int i=0;i<3;++i) {if(i)reply<<',';reply<<planner->initial[i];}
        reply<<"],\"path\":[";
        if (ok) for (std::size_t i=0;i<planner->path.size();++i) {
          const auto& p=planner->path[i];if(i)reply<<',';
          reply<<'['<<p.frenet_info.s<<','<<p.xg<<','<<p.yg<<','<<p.global_angle<<','<<p.curvature<<','<<p.d_curvature<<']';
        } reply<<"]}\n";
      } else if (command=="SPEED" && planner) {
        double horizon;std::size_t n,m;std::cin>>horizon>>n>>m;
        std::vector<SpeedLimitSample> caps(n);std::vector<obsST> regions(m);
        for(auto& c:caps)std::cin>>c.s>>c.speed;
        for(auto& o:regions)std::cin>>o.tmin>>o.tmax>>o.sLeftMin>>o.sLeftMax>>o.sRightMin>>o.sRightMax;
        ok=planner->PlanSpeed(horizon,caps,regions);
        reply<<"{\"ok\":"<<(ok?"true":"false")<<",\"error\":"<<std::quoted(planner->error())<<",\"trajectory\":[";
        if(ok)for(std::size_t i=0;i<planner->trajectory.size();++i){
          const auto& p=planner->trajectory[i];if(i)reply<<',';
          reply<<'['<<p.t<<','<<p.frenet_info.s<<','<<p.v<<','<<p.a<<','<<p.xg<<','<<p.yg<<','<<p.global_angle<<','<<p.curvature<<']';
        }reply<<"]}\n";
      } else if (command=="QUIT") return 0;
      else throw std::invalid_argument("Unknown worker request");
      if(!std::cin)throw std::invalid_argument("Malformed numeric request");
    }catch(const std::exception& e){reply<<"{\"ok\":false,\"error\":"<<std::quoted(e.what())<<"}\n";}
    reply.flush();
  }
}
