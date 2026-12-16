"""Persistent outer state sets for identified bicycles, using actual evidence.

State = centre geometry x speed interval x heading intervals. Correlations are
relaxed outwards. Boundary sweeps implement enclosing Minkowski sums and retain
disconnected components/holes instead of globally convexifying a filter.

Negative observations use a SUFFICIENT whole-body detectability certificate:
remove a centre tile only when its entire maximum-body bounding rectangle lies
in the public current-frame empty region. Thus every contour sample, for every
admissible body orientation/size/centre in that tile, would be visible under the
declared ANY_ELIGIBLE_UNBLOCKED_CONTOUR_SAMPLE model. Partial silhouettes, FOV /
range boundaries and shadows are retained. A circumscribed disk's edge is never
treated as an actual physical body point for exclusion.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import GeometryCollection, MultiPoint, Point
from shapely import wkb

from .bicycle_reachability import (
    InitialMotionState, MotionModelViolation, centre_envelope, expanded_angles,
    initial_motion_state, intersect_angles, maximum_turn_rate, _clip_halfplane,
)

MODEL = 'PERSISTENT_BOUNDED_TURN_BICYCLE_POSTERIOR_V1'
NEGATIVE_RULE = 'WHOLE_MAXIMUM_BODY_TILE_IN_CURRENT_FREE_V1'


class BicycleBeliefIncompatibility(MotionModelViolation):
    """Declared motion/sensor/measurement constraints have no common state."""


@dataclass(frozen=True)
class BicycleBeliefNumerics:
    negative_cell_m: float = .5
    sum_support_directions: int = 64

    def __post_init__(self):
        x = self.negative_cell_m
        if isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0:
            raise ValueError('Bicycle exclusion cell must be finite and positive')
        if type(self.sum_support_directions) is not int or self.sum_support_directions<8 or self.sum_support_directions%4:
            raise ValueError('Bicycle Minkowski support count must be a multiple of four, at least eight')


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measurement_signature(d):
    r = asdict(d)
    for key in ('measurement_time_s', 'x', 'y', 'vx', 'vy', 'body_yaw', 'length', 'width'):
        r[key] = float(r[key])
    return _hash(r)


def _signature(config, numerics):
    return _hash(dict(model=MODEL, bicycle=asdict(config.bicycle),
        motion=asdict(config.observed_motion), guard=config.geometry_guard_m,
        numerics=asdict(numerics), negative_rule=NEGATIVE_RULE))


def _checked(geometry):
    if not geometry.is_valid or not np.isfinite(shapely.get_coordinates(geometry)).all():
        raise ArithmeticError('Invalid bicycle outer set; no shrinking repair allowed')
    return geometry


def _union(parts):
    parts = [p for p in parts if not p.is_empty]
    return _checked(shapely.union_all(parts)) if parts else GeometryCollection()


def _regularize_outer(geometry,guard):
    """Remove sub-guard boundary noise only after two inclusion certificates.

    Simplification alone is NEVER accepted: the padded result must contain the
    whole input and lie within its4*guard outer neighborhood. Large holes and
    separated components therefore survive. On any failed certificate keep the
    original valid set. This regularizes positive reachable sets, not free space.
    """
    if geometry.is_empty:return geometry
    try:
        simple=geometry.simplify(guard/4,preserve_topology=True)
        candidate=simple.buffer(guard,join_style=2)
        band=geometry.buffer(4*guard,join_style=2)
        if candidate.is_valid and candidate.covers(geometry) and band.covers(candidate):
            return candidate
    except shapely.errors.GEOSException:
        pass
    return geometry


def _vertices(geometry):
    return np.asarray(geometry.exterior.coords if geometry.geom_type == 'Polygon' else geometry.coords)[:, :2]


def _components(geometry):
    pending = [geometry]
    while pending:
        p = pending.pop()
        if p.is_empty:
            continue
        if hasattr(p, 'geoms'):
            pending.extend(p.geoms)
        else:
            yield p


def outer_sum(centres, displacement, guard, directions=64):
    """Enclose a general set plus a convex displacement, retaining components."""
    if centres.is_empty or displacement.is_empty:
        return GeometryCollection()
    normals=np.column_stack((np.cos(np.arange(directions)*2*math.pi/directions),
                             np.sin(np.arange(directions)*2*math.pi/directions)))
    delta = _vertices(displacement.convex_hull)
    delta_support=np.max(delta@normals.T,axis=0)
    parts = []
    for part in _components(centres):
        hull=part.convex_hull
        convex=(part.equals(hull) or
                part.buffer(guard,join_style=2).covers(hull))
        if not convex:
            # For convex D and d0 in D:
            # A+D = (A+d0) union (boundary(A)+D).
            # If a+d is outside A+d0, trace the segment from a to
            # a+d-d0 to its first exit a' from A. Then a+d=a'+d'
            # with d' on[d0,d], hence in D. Include exterior AND hole
            # edges. This avoids triangulation-induced boundary growth.
            anchor=delta[0]
            parts.append(_checked(translate(part,xoff=float(anchor[0]),yoff=float(anchor[1]))))
            rings=(part.exterior,*part.interiors) if part.geom_type=='Polygon' else (part,)
            for ring in rings:
                coords=np.asarray(ring.coords)[:,:2]
                for left,right in zip(coords,coords[1:]):
                    cloud=np.vstack((delta+left,delta+right))
                    edge_hull=MultiPoint(cloud).convex_hull
                    outer=_checked(edge_hull.buffer(guard,join_style=2))
                    if not outer.covers(MultiPoint(cloud)):
                        raise ArithmeticError('Bicycle boundary sweep failed outward coverage')
                    parts.append(outer)
            continue
        part=hull
        # h(C+D,n)=h(C,n)+h(D,n). Finite enclosing halfplanes bound
        # complexity without accumulating thousands of nearly parallel faces.
        support=np.max(_vertices(part)@normals.T,axis=0)+delta_support+guard
        a,b,c,d=part.bounds;e,f,g,h=displacement.bounds
        points=[(a+e-4*guard,b+f-4*guard),(c+g+4*guard,b+f-4*guard),
                (c+g+4*guard,d+h+4*guard),(a+e-4*guard,d+h+4*guard)]
        for (nx,ny),upper in zip(normals,support):
            points=_clip_halfplane(points,float(nx),float(ny),float(upper))
            if len(points)<3:raise ArithmeticError('Bicycle Minkowski outer supports became empty')
        parts.append(_checked(shapely.Polygon(points)))
    return _regularize_outer(_union(parts),guard)


def _disk(x, y, radius):
    if radius == 0:
        return Point(x, y)
    return Point(x, y).buffer(radius/math.cos(math.pi/64), quad_segs=16)


@dataclass(frozen=True)
class BicycleBelief:
    key: tuple[str, str]
    time_s: float
    last_measurement_s: float
    source_measurement_sha256: str
    centre_wkb: bytes
    speed_lower_mps: float
    speed_upper_mps: float
    heading_intervals_rad: tuple
    parameters_sha256: str
    numerics: BicycleBeliefNumerics = BicycleBeliefNumerics()
    last_free_space_s: float | None = None
    last_sensor_signature: str | None = None
    excluded_tiles: int = 0
    excluded_area_m2: float = 0.

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in (self.time_s, self.last_measurement_s,
                self.speed_lower_mps, self.speed_upper_mps)) or
                not 0 <= self.last_measurement_s <= self.time_s+1e-8 or
                not 0 <= self.speed_lower_mps <= self.speed_upper_mps):
            raise ValueError('Invalid bicycle posterior clocks/speeds')
        if not self.heading_intervals_rad or any(not -math.pi-1e-10 <= a <= z <= math.pi+1e-10
                                                for a, z in self.heading_intervals_rad):
            raise ValueError('Invalid bicycle posterior headings')
        if self.last_free_space_s is not None and (not math.isfinite(self.last_free_space_s)
                or not 0<=self.last_free_space_s<=self.time_s+1e-8):
            raise ValueError('Bicycle posterior contains a future/invalid empty-space timestamp')
        geometry = _checked(self.centres)
        if geometry.is_empty:
            raise BicycleBeliefIncompatibility('Empty bicycle posterior is a model/evidence contradiction')

    @property
    def centres(self):
        return wkb.loads(self.centre_wkb)

    def digest_record(self):
        r = asdict(self)
        r['centre_wkb'] = self.centre_wkb.hex()
        r.update(model=MODEL, negative_rule=NEGATIVE_RULE)
        return r


def from_measurement(d, config, numerics=None, *, history=()):
    numerics = numerics or BicycleBeliefNumerics()
    b = config.bicycle
    if d.agent_type != 'bicycle' or d.length > b.maximum_length_m or d.width > b.maximum_width_m:
        raise BicycleBeliefIncompatibility('Unsupported bicycle class/body dimensions')
    seed = initial_motion_state(d, b, config.observed_motion, history)
    return BicycleBelief(d.key, d.measurement_time_s, d.measurement_time_s, measurement_signature(d),
        _disk(d.x, d.y, b.measured_position_error_m+config.geometry_guard_m).wkb,
        seed.speed_lower_mps, seed.speed_upper_mps, seed.heading_intervals_rad,
        _signature(config, numerics), numerics)


def _validate(belief, config):
    if belief.parameters_sha256 != _signature(config, belief.numerics):
        raise ValueError('Bicycle posterior motion/numerical assumptions changed; refreeze the model')


def predict_centres(belief, start_s, end_s, config):
    """Absolute-time interval sweep from one fixed posterior; no new sensing."""
    _validate(belief, config)
    a, z = start_s-belief.time_s, end_s-belief.time_s
    if not math.isfinite(a+z) or a < -1e-8 or z < a:
        raise ValueError('Invalid bicycle posterior prediction interval')
    a = max(0., a)
    if z < 1e-12:
        return belief.centres
    seed = InitialMotionState(belief.speed_lower_mps, belief.speed_upper_mps,
                              belief.heading_intervals_rad, 0)
    delta = centre_envelope(seed, a, z, config.bicycle, config.observed_motion,
                            config.geometry_guard_m)
    return outer_sum(belief.centres, delta, config.geometry_guard_m,belief.numerics.sum_support_directions)


def advance(belief, now, config):
    _validate(belief, config)
    dt = now-belief.time_s
    if not math.isfinite(dt) or dt < -1e-8:
        raise ValueError('Bicycle posterior clock moved backwards')
    if dt < 1e-12:
        return belief
    b, m = config.bicycle, config.observed_motion
    lo = max(0., belief.speed_lower_mps-b.maximum_deceleration_mps2*dt)
    hi = min(b.maximum_speed_mps, belief.speed_upper_mps+b.maximum_acceleration_mps2*dt)
    growth = maximum_turn_rate(lo, hi, m)*dt
    headings = intersect_angles(expanded_angles(belief.heading_intervals_rad, growth), ((-math.pi, math.pi),))
    return replace(belief, time_s=float(now), centre_wkb=predict_centres(belief, now, now, config).wkb,
                   speed_lower_mps=lo, speed_upper_mps=hi, heading_intervals_rad=headings)


def compatible_centres(centres, free, body_radius, cell_m, guard):
    """Remove only tiles whose EVERY possible whole body would be detectable.

    The tile's square enlarged by the maximum circumscribed-body radius covers
    every contour for every centre/orientation/dimension in that tile. Requiring
    that WHOLE rectangle inside current free space is conservative even for a
    sampled-contour detector. No boundary probe of the outer disk excludes a pose.
    """
    if centres.is_empty or free.is_empty or not centres.intersects(free):
        return centres, 0
    bounds = (max(centres.bounds[0], free.bounds[0]), max(centres.bounds[1], free.bounds[1]),
              min(centres.bounds[2], free.bounds[2]), min(centres.bounds[3], free.bounds[3]))
    if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
        return centres, 0
    xs = np.arange(math.floor(bounds[0]/cell_m), math.floor(bounds[2]/cell_m)+1)*cell_m
    ys = np.arange(math.floor(bounds[1]/cell_m), math.floor(bounds[3]/cell_m)+1)*cell_m
    x, y = np.meshgrid(xs, ys)
    tiles = shapely.box(x.ravel(), y.ravel(), x.ravel()+cell_m, y.ravel()+cell_m)
    eligible = np.asarray(shapely.intersects(centres, tiles), bool)
    tiles = tiles[eligible]
    if not len(tiles):
        return centres, 0
    rect = shapely.bounds(tiles)
    r = body_radius+guard
    envelopes = shapely.box(rect[:, 0]-r, rect[:, 1]-r, rect[:, 2]+r, rect[:, 3]+r)
    excluded = np.asarray(shapely.covers(free, envelopes), bool)
    if not excluded.any():
        return centres, 0
    forbidden = _union(tiles[excluded])
    return _checked(centres.difference(forbidden)), int(excluded.sum())


def update_bicycle_beliefs(previous, packet, config, *, sensor_config, history=(), numerics=None):
    """Propagate -> intersect positive evidence -> intersect negative evidence.

    With no fresh observation, return the timestamped posterior unchanged;
    prediction includes ALL elapsed time. Never relabel it as a fresh state.
    """
    from planning_control.free_space_observation import parse_free_space, MODEL as FREE_MODEL
    old = {b.key: b for b in previous}
    tracks = {t.last_measurement.key: t for t in packet.tracks if t.last_measurement.agent_type == 'bicycle'}
    if len(old) != len(previous) or old.keys()-tracks.keys():
        raise ValueError('Missing/duplicate retained bicycle identity')
    evidence = parse_free_space(packet.free_space, scene_uid=packet.scene_uid,
        time_s=packet.source_time_s, frame=packet.source_left_frame, ego=packet.ego, config=sensor_config)
    negative = evidence is not None and evidence.model == FREE_MODEL and 'bicycle' in sensor_config['target_classes']
    result = []
    for key, track in sorted(tracks.items()):
        d = track.last_measurement
        opts = numerics or (old[key].numerics if key in old else BicycleBeliefNumerics())
        if key in old:
            posterior = old[key]
            if opts != posterior.numerics:
                raise ValueError('Bicycle posterior exclusion grid changed; refreeze')
            fresh = d.measurement_time_s > posterior.last_measurement_s+1e-9
            if not fresh and measurement_signature(d) != posterior.source_measurement_sha256:
                raise ValueError('Changed bicycle measurement at an accepted timestamp')
        else:
            posterior = from_measurement(d, config, opts, history=history)
            fresh = False
        if fresh or negative:
            posterior = advance(posterior, packet.source_time_s, config)
        if fresh:
            if abs(d.measurement_time_s-packet.source_time_s) > 1e-8:
                raise ValueError('New bicycle measurement must be current')
            measured = from_measurement(d, config, opts, history=history)
            xy = _checked(posterior.centres.intersection(measured.centres))
            lo = max(posterior.speed_lower_mps, measured.speed_lower_mps)
            hi = min(posterior.speed_upper_mps, measured.speed_upper_mps)
            headings = intersect_angles(posterior.heading_intervals_rad, measured.heading_intervals_rad)
            if xy.is_empty or lo > hi or not headings:
                raise BicycleBeliefIncompatibility('Bicycle motion/positive observation incompatible: '+':'.join(key))
            posterior = replace(posterior, last_measurement_s=d.measurement_time_s,
                source_measurement_sha256=measured.source_measurement_sha256, centre_wkb=xy.wkb,
                speed_lower_mps=lo, speed_upper_mps=hi, heading_intervals_rad=headings)
        if negative:
            prior = posterior.centres
            xy, count = compatible_centres(prior, evidence.free, config.bicycle.body_radius_m,
                                          opts.negative_cell_m, config.geometry_guard_m)
            if xy.is_empty:
                raise BicycleBeliefIncompatibility('All bicycle states contradicted by current evidence: '+':'.join(key))
            posterior = replace(posterior, centre_wkb=xy.wkb, last_free_space_s=packet.source_time_s,
                last_sensor_signature=evidence.sensor_signature_sha256, excluded_tiles=count,
                excluded_area_m2=max(0., float(prior.area-xy.area)))
        _validate(posterior, config)
        result.append(posterior)
    return tuple(result)


def body_occupancy(belief, now, start, end, config, *, measurement):
    if (belief.key != measurement.key or belief.source_measurement_sha256 != measurement_signature(measurement)
            or belief.time_s > now+1e-8 or not now <= start <= end
            or end-now > config.maximum_future_horizon_s+1e-8):
        raise ValueError('Bicycle posterior/request/source mismatch')
    centres = predict_centres(belief, start, end, config)
    radius = config.bicycle.body_radius_m+config.geometry_guard_m
    return outer_sum(centres, _disk(0., 0., radius), config.geometry_guard_m,belief.numerics.sum_support_directions)
