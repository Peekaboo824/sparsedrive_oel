#!/usr/bin/env python
"""Road-form labels from nuScenes map geometry, independent of ego motion.
Intersection: the current-to-future evaluation path intersects mapped junctions.
Outside junctions: nearest mapped CAR lane's local absolute curvature.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from shapely.prepared import prep
from nuscenes.map_expansion.map_api import NuScenesMap

CATEGORIES = ['Straight', 'Curved', 'Intersection']
WINDOW_M = 30.0
BEND_DEGREES = 10.0
RESOLUTION_M = 0.5

class RoadGeometry:
    def __init__(self, root):
        self.map = NuScenesMap(dataroot=str(Path(root) / 'data/nuscenes'), map_name='boston-seaport')
        polygons = [self.map.extract_polygon(r['polygon_token']) for r in self.map.road_segment if r['is_intersection']]
        self.repaired = sum(not p.is_valid for p in polygons)
        self.intersections = unary_union([p if p.is_valid else p.buffer(0) for p in polygons])
        self.prepared = prep(self.intersections)
        self.n_intersections = len(polygons)
        tokens = [r['token'] for r in self.map.lane if r['lane_type'] == 'CAR']
        self.lanes = {}
        point_blocks, lane_ids, point_ids = [], [], []
        for token, raw in self.map.discretize_lanes(tokens, RESOLUTION_M).items():
            p = np.asarray(raw, dtype=np.float64)
            if len(p) < 2:
                continue
            keep = np.r_[True, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) > 1e-7]
            p = p[keep]
            if len(p) < 2:
                continue
            s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
            self.lanes[token] = (p, s, np.unwrap(p[:, 2]))
            point_blocks.append(p[:, :2]); lane_ids.extend([token] * len(p)); point_ids.extend(range(len(p)))
        self.lane_ids = lane_ids
        self.point_ids = point_ids
        self.tree = cKDTree(np.concatenate(point_blocks))

    def lane_window(self, token, point_index):
        p, s, yaw = self.lanes[token]
        start = min(max(float(s[point_index]) - WINDOW_M / 2, 0.), max(float(s[-1]) - WINDOW_M, 0.))
        end = min(float(s[-1]), start + WINDOW_M)
        ss = np.r_[start, s[(s > start) & (s < end)], end]
        yy = np.interp(ss, s, yaw)
        variation = float(np.degrees(np.abs(np.diff(yy)).sum()))
        length = end - start
        # Normalize by map arc length so short lane records are not automatically straight.
        bend = variation * WINDOW_M / length
        xy = np.column_stack([np.interp(ss, s, p[:, k]) for k in [0, 1]])
        return xy, length, variation, bend

    def classify(self, global_xy):
        xy = np.asarray(global_xy)[:, :2]
        path = LineString(xy) if np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() > 1e-9 else Point(xy[0])
        hit = bool(self.prepared.intersects(path))
        distance, point = self.tree.query(xy[0])
        token = self.lane_ids[point]; index = self.point_ids[point]
        _, length, variation, bend = self.lane_window(token, index)
        category = 'Intersection' if hit else 'Curved' if bend > BEND_DEGREES else 'Straight'
        return {
            'scenario': category,
            'map_intersection_hit': hit,
            'map_intersection_current_hit': bool(self.prepared.intersects(Point(xy[0]))),
            'distance_to_intersection_m': float(path.distance(self.intersections)),
            'map_lane_token': token,
            'map_lane_point_index': int(index),
            'map_centerline_distance_m': float(distance),
            'map_window_length_m': float(length),
            'map_window_heading_variation_deg': float(variation),
            'map_bend_deg_per_30m': float(bend),
            'road_geometry_low_support': bool(not hit and (distance > 5 or length < 5)),
            'road_label_source': 'map_intersection_polygon' if hit else 'nearest_map_lane_curvature',
        }

    def protocol(self):
        return {
            'taxonomy': 'road_form_only',
            'categories': CATEGORIES,
            'All_is_aggregate_not_exclusive_class': True,
            'geometry_source': 'nuScenes Boston road_segment intersection polygons and CAR-lane arcline_path_3; no model predictions or ego-action thresholds',
            'intersection_polygons': self.n_intersections,
            'invalid_polygons_repaired_buffer0': self.repaired,
            'mapped_CAR_lanes': len(self.lanes),
            'thresholds': {'centerline_resolution_m': RESOLUTION_M, 'local_lane_window_m': WINDOW_M, 'straight_max_abs_heading_variation_deg_per_30m': BEND_DEGREES, 'low_support_centerline_distance_above_m': 5., 'low_support_window_length_below_m': 5.},
            'primary_priority': ['Intersection', 'Curved', 'Straight'],
            'tags_overlap': False,
            'intersection_definition': 'Current-to-future-six-step human-GT ego-center path intersects road_segment.is_intersection=True polygons, including a stationary point within a junction. This describes the evaluation road segment, not merely current ego location.',
            'nonintersection_definition': 'Nearest sampled CAR-lane centerline to current GT global ego position (connectors excluded outside junctions); up to 30m of lane arclength, centered and shifted to remain inside lane record; absolute unwrapped map-tangent variation normalized to 30m. Curved if >10 degrees per 30m; otherwise Straight. No speed, ego heading change or turning command enters the label.',
            'map_support_limitation': 'All eligible frames are assigned. Outside junctions, centerline distance >5m or available lane length <5m is flagged low_support; nearest mapped lane is a road-form proxy in such cases. Counts and a sensitivity table excluding these frames are reported.',
        }
