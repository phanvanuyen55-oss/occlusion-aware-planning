"""Persistent set-valued lost-vehicle filter from public current sensor evidence.

State outer set = (possibly disconnected XY centre set) x [v_low,v_high].
Position/speed correlations are relaxed outwards. A fixed last observed motion
direction (optional heading cone), nonnegative bounded speed and lateral drift
are the V3 engineering model. Positive measurements intersect the propagated
set. Negative evidence removes only poses with a body probe in certified EMPTY
space. Centre, corners and edge midpoints are sufficient exclusion witnesses;
other body intersections can remain conservative rather than be over-pruned.
No actor lifetime, truth query, convex-hull repair or track expiry is used.
"""
from dataclasses import dataclass,replace
from collections import Counter
import math

from shapely import wkb,get_coordinates
from shapely.errors import GEOSException
from shapely.affinity import translate
from shapely.geometry import LineString,MultiPoint,MultiPolygon

from .occupancy import checked,components,maximum_travel,outer_disk,union
from .vehicle_reachability import occluder_motion_bounds


class VehicleBeliefIncompatibility(ValueError):
    """No state satisfies the declared dynamics and accepted current evidence."""


_geometry_counts=Counter()


def geometry_diagnostics():return dict(_geometry_counts)


def _outer_segment_cover(geometry,dx,dy,guard):
    """Derive an enclosing cover from VALID inputs, never repair an invalid union.

    A convex set containing A and A+d contains every A+lambda*d. Construct one
    such cover per original component, verify both endpoint inclusions, and
    merge only touching/numerically adjacent covers. Disjoint branches survive.
    This can conservatively fill a component's concavity; it cannot lose a
    reachable point. No buffer(0)/make_valid/shrinking polygon repair is used.
    """
    checked(geometry);parts=[geometry];covers=[];endpoints=[]
    while parts:
        part=parts.pop()
        if part.is_empty:continue
        if hasattr(part,'geoms'):parts.extend(part.geoms);continue
        moved=MultiPoint([(float(p[0])+dx,float(p[1])+dy) for p in get_coordinates(part)])
        coordinates=[tuple(p) for p in get_coordinates(part)]+[tuple(p) for p in get_coordinates(moved)]
        cover=MultiPoint(coordinates).convex_hull.buffer(2*guard,quad_segs=1,join_style=2)
        inverse=translate(cover,xoff=-dx,yoff=-dy)
        if not cover.is_valid or not cover.covers(part) or not cover.covers(moved) or not inverse.is_valid or not inverse.covers(part):
            raise ArithmeticError('Cannot verify outward segment cover')
        covers.append(cover);endpoints.extend((part,moved))
    # Build a valid MultiPolygon directly. Avoid asking GEOS to dissolve the
    # same nearly coincident edges that made the exact union invalid.
    while True:
        pair=next(((i,j) for i in range(len(covers)) for j in range(i+1,len(covers))
            if covers[i].distance(covers[j])<=4*guard),None)
        if pair is None:break
        i,j=pair;a,b=covers[i],covers[j]
        merged=MultiPoint([tuple(p) for p in get_coordinates(a)]+[tuple(p) for p in get_coordinates(b)]).convex_hull.buffer(
            2*guard,quad_segs=1,join_style=2)
        if not merged.is_valid or not merged.covers(a) or not merged.covers(b):
            raise ArithmeticError('Cannot verify component-cover merge')
        covers[i]=merged;covers.pop(j)
    result=covers[0] if len(covers)==1 else MultiPolygon(covers)
    if not result.is_valid or not all(result.covers(part) for part in endpoints):
        raise ArithmeticError('Invalid or nonenclosing fallback cover')
    _geometry_counts['verified_outer_segment_covers']+=1
    return result


def _verified_translate(geometry,dx,dy,guard):
    """Translate valid reachability geometry, enclosing any numeric degeneration."""
    checked(geometry)
    moved=translate(geometry,xoff=dx,yoff=dy)
    if moved.is_valid:return moved
    # A zero-length segment cover gives valid convex outer pieces in SOURCE
    # coordinates. Translating these robust pieces does not bring the original
    # (untranslated) state back into the result.
    source_cover=_outer_segment_cover(geometry,0.,0.,guard)
    moved=translate(source_cover,xoff=dx,yoff=dy)
    inverse=translate(moved,xoff=-dx,yoff=-dy)
    if not moved.is_valid or not inverse.is_valid or not inverse.covers(geometry):
        raise ArithmeticError('Cannot verify outward affine cover')
    _geometry_counts['verified_outer_affine_covers']+=1
    return moved


def _outer_regularize(geometry,guard):
    """Bound numerical vertex growth using only VERIFIED enclosing candidates.

    Simplification alone is prohibited: it can shrink reachable sets. Here an
    outward offset is accepted only if it covers the complete unsimplified
    result (including every disconnected piece). Failure retains the original.
    This is an outer relaxation of valid geometry, never an invalidity repair.
    """
    checked(geometry)
    if len(geometry.wkb)<=4096:return geometry
    simple=geometry.simplify(guard,preserve_topology=True)
    for scale in (2.,4.,8.):
        candidate=simple.buffer(scale*guard,quad_segs=1,join_style=2)
        if candidate.is_valid and candidate.covers(geometry):return candidate
    return geometry


def _segment_sum(geometry,dx,dy,guard):
    """Exact real-arithmetic Minkowski extrusion, including hole boundaries.

    A swept point either comes from an endpoint copy or crosses a boundary
    during translation. Adding every boundary-edge parallelogram covers it.
    Unlike a convex hull, this does not fill arbitrary gaps between branches.
    """
    checked(geometry)
    if geometry.is_empty or math.hypot(dx,dy)<1e-14:return geometry
    pieces=[geometry,_verified_translate(geometry,dx,dy,guard)]
    for part in components(geometry):
        if part.geom_type=='Polygon':rings=[part.exterior,*part.interiors]
        elif part.geom_type in ('LineString','LinearRing'):rings=[part]
        elif part.geom_type=='Point':
            pieces.append(LineString([(part.x,part.y),(part.x+dx,part.y+dy)]));continue
        else:
            pieces.append(_segment_sum(part,dx,dy,guard));continue
        for ring in rings:
            vertices=list(ring.coords)
            for a,b in zip(vertices,vertices[1:]):
                # Exact segment+segment sum, including collinear degeneracy.
                pieces.append(MultiPoint([a,b,(b[0]+dx,b[1]+dy),(a[0]+dx,a[1]+dy)]).convex_hull)
    try:combined=union(pieces)
    except (ArithmeticError,GEOSException):
        _geometry_counts['exact_union_invalid_or_failed']+=1
        return _outer_segment_cover(geometry,dx,dy,guard)
    return _outer_regularize(combined,guard)


def rectangle_sum(geometry,heading,lo,hi,lateral,guard=1e-6):
    if geometry.is_empty:return geometry
    u=(math.cos(heading),math.sin(heading));n=(-u[1],u[0])
    base=_verified_translate(geometry,lo*u[0]-lateral*n[0],lo*u[1]-lateral*n[1],guard)
    return _segment_sum(_segment_sum(base,(hi-lo)*u[0],(hi-lo)*u[1],guard),2*lateral*n[0],2*lateral*n[1],guard)


@dataclass(frozen=True)
class VehicleBelief:
    key: tuple[str,str]
    time_s: float
    last_measurement_s: float
    centre_wkb: bytes
    speed_lower_mps: float
    speed_upper_mps: float
    speed_cap_mps: float
    direction_rad: float
    direction_error_rad: float
    body_yaw_rad: float
    length_m: float
    width_m: float
    last_free_space_time_s: float | None = None

    @property
    def centres(self):return wkb.loads(self.centre_wkb)

    def digest_record(self):
        from dataclasses import asdict
        record=asdict(self);record['centre_wkb']=self.centre_wkb.hex();return record


def from_track(track,config):
    d=track.last_measurement;b=occluder_motion_bounds(track,d.measurement_time_s,config)
    centres=outer_disk(d.x,d.y,config.occluder_position_error_m+config.geometry_guard_m)
    return VehicleBelief(d.key,d.measurement_time_s,d.measurement_time_s,centres.wkb,
        b.speed_lower_mps,b.speed_upper_mps,b.effective_speed_cap_mps,b.direction_rad,b.direction_error_rad,
        d.body_yaw,d.length,d.width)


def _minimum_travel(speed,deceleration,time):
    moving=min(time,speed/deceleration)
    return speed*moving-.5*deceleration*moving*moving


def predicted_centres(belief,start,end,config):
    lo=start-belief.time_s;hi=end-belief.time_s
    if lo< -1e-8 or hi<lo or not math.isfinite(lo+hi):raise ValueError('Invalid vehicle posterior prediction interval')
    lo=max(0.,lo);hi=max(0.,hi)
    lower=_minimum_travel(belief.speed_lower_mps,config.occluder_maximum_deceleration_mps2,lo)*math.cos(belief.direction_error_rad)
    upper=maximum_travel(belief.speed_upper_mps,config.occluder_maximum_acceleration_mps2,belief.speed_cap_mps,hi)
    lateral=upper*math.sin(belief.direction_error_rad)+config.occluder_lateral_velocity_bound_mps*hi
    return rectangle_sum(belief.centres,belief.direction_rad,lower,upper,lateral,config.geometry_guard_m)


def advance(belief,time,config):
    if abs(time-belief.time_s)<1e-10:return belief
    geometry=predicted_centres(belief,time,time,config);dt=time-belief.time_s
    return replace(belief,time_s=time,centre_wkb=geometry.wkb,
        speed_lower_mps=max(0.,belief.speed_lower_mps-config.occluder_maximum_deceleration_mps2*dt),
        speed_upper_mps=min(belief.speed_cap_mps,belief.speed_upper_mps+config.occluder_maximum_acceleration_mps2*dt))


def body_envelope(belief,start,end,config):
    centres=predicted_centres(belief,start,end,config)
    return rectangle_sum(centres,belief.body_yaw_rad,-belief.length_m/2,belief.length_m/2,belief.width_m/2,config.geometry_guard_m)


def compatible_centres(belief,free):
    """Inner approximation of incompatible centres, NOT an outer exclusion set.

    For a fixed measured OBB, every selected offset r belongs to the body. If
    centre+r lies in certified free space F, that centre is impossible. Hence
    remove the union of F-r for nine actual body points. Finite body probes can
    miss an exclusion, but cannot exclude a compatible pose. In particular, do
    not outer-buffer or convexify the forbidden region.
    """
    centres=belief.centres;c,s=math.cos(belief.body_yaw_rad),math.sin(belief.body_yaw_rad)
    for x in (-belief.length_m/2,0.,belief.length_m/2):
        for y in (-belief.width_m/2,0.,belief.width_m/2):
            dx=c*x-s*y;dy=s*x+c*y
            forbidden=translate(free,xoff=-dx,yoff=-dy)
            if not forbidden.is_valid:
                _geometry_counts['invalid_empty_translation_skipped']+=1;continue
            try:candidate=centres.difference(forbidden)
            except GEOSException:
                _geometry_counts['failed_empty_difference_skipped']+=1;continue
            if not candidate.is_valid:
                _geometry_counts['invalid_empty_difference_skipped']+=1;continue
            centres=candidate
    return centres


def update_vehicle_beliefs(previous,packet,config):
    """Propagate -> intersect positives -> intersect free-space-compatible poses.

    Old logs without depth evidence and no prior posterior use unchanged V3
    propagation. Once activated, evidence persists; a missed frame adds no new
    negative evidence. Geometry contradictions fail transactionally.
    """
    if not previous and packet.free_space is None:return ()
    old={b.key:b for b in previous};result=[];now=packet.source_time_s
    free=(None if packet.free_space is None else packet.free_space.free.buffer(-config.geometry_guard_m))
    for track in packet.tracks:
        d=track.last_measurement
        if d.agent_type not in ('car','truck','bus'):continue
        if d.key in old:
            b=advance(old[d.key],now,config)
            if d.measurement_time_s>b.last_measurement_s+1e-9:
                measured=from_track(track,config)
                if abs(measured.time_s-now)>1e-8:raise ValueError('New vehicle measurement is not current')
                positions=checked(b.centres.intersection(measured.centres))
                vlo=max(b.speed_lower_mps,measured.speed_lower_mps);vhi=min(b.speed_upper_mps,measured.speed_upper_mps)
                if positions.is_empty or vlo>vhi+1e-8:
                    raise VehicleBeliefIncompatibility('Vehicle dynamics/positive observation incompatible: '+':'.join(d.key))
                # Heading/body measurements renew the fixed-direction anchor.
                b=replace(measured,centre_wkb=positions.wkb,speed_lower_mps=vlo,speed_upper_mps=max(vlo,vhi),
                    last_free_space_time_s=b.last_free_space_time_s)
        else:b=advance(from_track(track,config),now,config)
        if free is not None:
            centres=compatible_centres(b,free)
            if centres.is_empty:
                raise VehicleBeliefIncompatibility('All vehicle states contradicted by current free-space evidence: '+':'.join(d.key))
            b=replace(b,centre_wkb=centres.wkb,last_free_space_time_s=now)
        result.append(b)
    return tuple(result)
