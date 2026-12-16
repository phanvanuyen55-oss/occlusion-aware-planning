"""Shared angular coverage and area geometry; no actors, history or truth IO.

Point membership is analytic. Polygon arcs are inscribed approximations with
an explicitly bounded radial error, separate from point/ray tolerances.
"""
from copy import deepcopy
from functools import lru_cache
import math

from shapely.affinity import translate
from shapely.geometry import GeometryCollection, Point, Polygon
from shapely.ops import unary_union

COVERAGE_SCHEMA = dict(mode=str, range_m=float,
    sectors=[dict(name=str, center_deg=float, fov_deg=float)],
    polygon_radial_tolerance_m=float, reference_url=str, model_assumptions=[str])


def resolve_coverage(sensor, policy):
    """Keep the exact legacy map unless a case explicitly opts into a union."""
    result = deepcopy(sensor)
    if policy is None:
        return result
    if policy['mode'] not in ('single_sector', 'sector_union'):
        raise ValueError('Unsupported perception_coverage.mode')
    if not math.isfinite(policy['range_m']) or policy['range_m'] <= 0:
        raise ValueError('perception_coverage.range_m must be positive')
    tolerance = policy['polygon_radial_tolerance_m']
    if not math.isfinite(tolerance) or not 0 < tolerance < policy['range_m']:
        raise ValueError('Invalid coverage polygon radial tolerance')
    sectors = policy['sectors']
    if not sectors or len({x['name'] for x in sectors}) != len(sectors):
        raise ValueError('Coverage sectors must be nonempty and have unique names')
    for s in sectors:
        if not s['name'] or not math.isfinite(s['center_deg']) or not -180 <= s['center_deg'] <= 180:
            raise ValueError('Invalid sector name or center angle')
        if not math.isfinite(s['fov_deg']) or not 0 < s['fov_deg'] <= 360:
            raise ValueError('Invalid sector width')
    if policy['mode'] == 'single_sector':
        if (len(sectors) != 1 or sectors[0]['center_deg'] != 0 or
            sectors[0]['fov_deg'] != sensor['sensor_fov_deg'] or policy['range_m'] != sensor['sensor_range_m']):
            raise ValueError('single_sector explicitly preserves the referenced legacy front sector')
        return result
    result.update(sensor_range_m=policy['range_m'], sensor_coverage_mode='sector_union',
        sensor_sectors=[[s['center_deg'], s['fov_deg']] for s in sectors],
        coverage_polygon_tolerance_m=tolerance)
    return result


def is_union(config):
    return getattr(config, 'sensor_coverage_mode', 'single_sector') == 'sector_union'


@lru_cache(maxsize=64)
def angular_union(specs, tolerance_rad=0.):
    """Closed relative intervals on [-pi,pi], explicitly split at the seam."""
    intervals = []
    for center, width in specs:
        if width >= 360:
            return ((-math.pi, math.pi),)
        start = (center - width / 2 + 180) % 360 - 180
        end = start + width
        intervals.append((math.radians(start), math.radians(min(end, 180))))
        if end > 180:
            intervals.append((-math.pi, math.radians(end - 360)))
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + tolerance_rad:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return tuple(merged)


def sector_specs(config):
    return tuple(tuple(s) for s in getattr(config, 'sensor_sectors', ()))


def full_circle(config):
    return angular_union(sector_specs(config), config.angular_tolerance_rad) == ((-math.pi, math.pi),)


def angle_in_union(angle, config):
    intervals = angular_union(sector_specs(config), config.angular_tolerance_rad)
    return any(a - config.angular_tolerance_rad <= angle <= b + config.angular_tolerance_rad for a, b in intervals)


def coverage_origin(ego, config):
    offset = getattr(config, 'observer_longitudinal_offset_m', 0.)
    return (ego.x + offset * math.cos(ego.phi), ego.y + offset * math.sin(ego.phi))


@lru_cache(maxsize=64)
def _disk(radius, tolerance):
    count = max(8, math.ceil(math.pi / (4 * math.acos(1 - tolerance / radius))))
    return Point(0, 0).buffer(radius, quad_segs=count)


def coverage_polygon(origin, yaw, config):
    """Union shape, sharing the same radius/origin as analytic membership."""
    radius = config.sensor_range_m
    tolerance = getattr(config, 'coverage_polygon_tolerance_m', .001)
    if full_circle(config):
        # The exact disk is yaw invariant. A fixed world-phase mesh avoids
        # discretization noise merely from rotating its polygon vertices.
        return translate(_disk(radius, tolerance), xoff=origin[0], yoff=origin[1])
    maximum_step = 2 * math.acos(1 - tolerance / radius)
    pieces = []
    for a, b in angular_union(sector_specs(config)):
        n = max(1, math.ceil((b - a) / maximum_step))
        arc = [(origin[0] + radius*math.cos(yaw+a+(b-a)*i/n),
                origin[1] + radius*math.sin(yaw+a+(b-a)*i/n)) for i in range(n+1)]
        pieces.append(Polygon([origin, *arc]))
    return unary_union(pieces)


def circular_occlusion_shadow(poly, origin, domain, radius):
    """Convex-OBB silhouette, using the shortest angular arc across +/-pi.

    Called with lawful observed footprints by the risk geometry adapter. Its
    far cap is outside the coverage disk; no hidden actor state is queried.
    """
    if poly.is_empty:
        return GeometryCollection()
    if poly.covers(Point(origin)):
        return domain.difference(poly)
    vertices = list(poly.exterior.coords)[:-1]
    angular = sorted((math.atan2(y-origin[1], x-origin[0]) % (2*math.pi), (x, y)) for x, y in vertices)
    if len(angular) < 2:
        return GeometryCollection()
    gaps = [(angular[(i+1) % len(angular)][0] + (2*math.pi if i == len(angular)-1 else 0) - a[0], i)
            for i, a in enumerate(angular)]
    _, index = max(gaps)
    start_angle, start_point = angular[(index+1) % len(angular)]
    end_angle, end_point = angular[index]
    if end_angle < start_angle:
        end_angle += 2*math.pi
    far_radius = 2*radius + max(math.hypot(x-origin[0], y-origin[1]) for x, y in vertices) + 1.
    n = max(1, math.ceil((end_angle-start_angle) / math.radians(5)))
    arc = [(origin[0] + far_radius*math.cos(end_angle-(end_angle-start_angle)*i/n),
            origin[1] + far_radius*math.sin(end_angle-(end_angle-start_angle)*i/n)) for i in range(n+1)]
    return Polygon([start_point, end_point, *arc]).buffer(0).intersection(domain).difference(poly)
