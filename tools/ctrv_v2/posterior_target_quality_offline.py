#!/usr/bin/env python3
"""Offline GT audit of CTRV targets using saved, decoded evaluation detections.

GT is used only to score targets, never to initialize, associate, or update EKF.
Evaluation scores include quality rescore and are NOT training raw logits.
"""
import argparse
import copy
import csv
import gc
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from mmcv import Config
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from projects.mmdet3d_plugin.models.dynamics.agent_track_bank import AgentTrackBank, associate
from projects.mmdet3d_plugin.models.dynamics.posterior import predict_track_copy


def transform(info):
    a, b = np.eye(4), np.eye(4)
    a[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    a[:3, 3] = info['lidar2ego_translation']
    b[:3, :3] = Quaternion(info['ego2global_rotation']).rotation_matrix
    b[:3, 3] = info['ego2global_translation']
    return b @ a


def to_world(xy, matrix):
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if not len(xy):
        return xy
    homogeneous = np.column_stack((xy, np.zeros(len(xy)), np.ones(len(xy))))
    return (homogeneous @ matrix.T)[:, :2]


def detections(result, matrix, threshold, vehicle_ids):
    d = result['img_bbox']
    boxes = d['boxes_3d'].detach().cpu().numpy()
    labels = d['labels_3d'].detach().cpu().numpy()
    scores = d['scores_3d'].detach().cpu().numpy()
    good = np.isfinite(boxes[:, :2]).all(1) & np.isfinite(scores)
    good &= (scores > threshold) & np.isin(labels, vehicle_ids)
    return to_world(boxes[good, :2], matrix), labels[good], scores[good]


def ground_truth(info, matrix, class_ids, vehicle_ids):
    boxes = np.asarray(info['gt_boxes'])
    labels = np.array([class_ids.get(str(n), -1) for n in info['gt_names']])
    mask = np.asarray(info.get('valid_flag', np.ones(len(boxes), bool))).astype(bool)
    mask &= np.isin(labels, vehicle_ids)
    return (to_world(boxes[mask, :2], matrix), labels[mask],
            np.asarray(info['instance_inds'])[mask])


def match_truth(xy, labels, gt_xy, gt_labels, radius=2.0):
    if not len(xy) or not len(gt_xy):
        return {}
    distance = np.linalg.norm(xy[:, None] - gt_xy[None], axis=2)
    cost = np.where((labels[:, None] == gt_labels[None]) &
                    (distance <= radius), distance, 1e9)
    rows, cols = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < 1e9}


def describe(rows, counts):
    result = dict(counts, gt_verified_pairs=len(rows))
    for metric in ('detection_error_m', 'prior_error_m', 'posterior_error_m'):
        values = np.array([r[metric] for r in rows])
        result[metric] = (dict(mean=float(values.mean()),
                               median=float(np.median(values)),
                               p90=float(np.quantile(values, .9)))
                          if len(values) else None)
    result['posterior_beats_detection_fraction'] = (
        sum(r['posterior_error_m'] < r['detection_error_m'] for r in rows) / len(rows)
        if rows else None)
    linked = [r for r in rows if r['current_gt_instance'] is not None]
    result['track_identity_checked_pairs'] = len(linked)
    result['track_identity_agreement_fraction'] = (
        sum(r['current_gt_instance'] == r['next_gt_instance'] for r in linked) / len(linked)
        if linked else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--annotations', type=Path,
                        default=ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--max-scenes', type=int, default=0)
    parser.add_argument('--gates', type=float, nargs='+', default=[9.21, 5.99])
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Refusing to overwrite ' + str(args.output_dir))
    config = Config.fromfile(str(args.config))
    cfg = dict(config.model.evo_cfg)
    vehicle_ids = np.asarray(cfg['dynamics_vehicle_class_ids'])
    class_ids = {name: i for i, name in enumerate(config.class_names)}
    with args.annotations.open('rb') as f:
        infos = sorted(pickle.load(f)['infos'], key=lambda item: item['timestamp'])
    with args.results.open('rb') as f:
        results = pickle.load(f)
    if len(infos) != len(results):
        raise ValueError('Validation infos and results lengths differ')
    matrices = [transform(info) for info in infos]
    history = [detections(r, t, cfg['ekf_detection_threshold'], vehicle_ids)
               for r, t in zip(results, matrices)]
    following = [detections(r, t, cfg['PSEUDO_LABEL_THRESHOLD'], vehicle_ids)
                 for r, t in zip(results, matrices)]
    del results
    gc.collect()
    scenes = defaultdict(list)
    for index, info in enumerate(infos):
        scenes[info['scene_token']].append(index)
    selected = sorted(scenes)[:args.max_scenes] if args.max_scenes else sorted(scenes)
    rows = {gate: [] for gate in args.gates}
    counts = {gate: dict(valid_frame_pairs=0, candidate_tracks=0,
                         next_detections=0, associated_pairs=0,
                         next_detections_matched_gt=0) for gate in args.gates}
    for scene in selected:
        frames = scenes[scene]
        for offset in range(max(2, int(cfg['ekf_min_observations']) - 1), len(frames) - 1):
            current, future = frames[offset:offset + 2]
            delta_t = (infos[future]['timestamp'] - infos[current]['timestamp']) / 1e6
            if abs(delta_t - cfg['ekf_motion_step_seconds']) > cfg['ekf_time_tolerance']:
                continue
            bank = AgentTrackBank(cfg)
            for index in frames[max(0, offset + 1 - cfg['ekf_history_length']):offset + 1]:
                xy, labels, _ = history[index]
                bank.step(infos[index]['timestamp'] / 1e6, xy, labels)
            candidates = []
            for track in bank.reliable_tracks():
                candidate = predict_track_copy(bank, track, infos[future]['timestamp'] / 1e6)
                if candidate is not None:
                    candidate['current_xy'] = track['ekf'].x[:2].copy()
                    candidates.append(candidate)
            xy, labels, scores = following[future]
            gt_xy, gt_labels, gt_ids = ground_truth(
                infos[future], matrices[future], class_ids, vehicle_ids)
            future_matches = match_truth(xy, labels, gt_xy, gt_labels)
            curr_gt_xy, curr_gt_labels, curr_gt_ids = ground_truth(
                infos[current], matrices[current], class_ids, vehicle_ids)
            current_matches = match_truth(
                np.asarray([c['current_xy'] for c in candidates]).reshape(-1, 2),
                np.asarray([c['label'] for c in candidates]),
                curr_gt_xy, curr_gt_labels)
            for gate in args.gates:
                tally = counts[gate]
                tally['valid_frame_pairs'] += 1
                tally['candidate_tracks'] += len(candidates)
                tally['next_detections'] += len(xy)
                tally['next_detections_matched_gt'] += len(future_matches)
                matches = associate(xy, labels, candidates, gate,
                                    cfg['ekf_max_association_distance'])
                tally['associated_pairs'] += len(matches)
                for det_index, track_index in matches:
                    if det_index not in future_matches:
                        continue
                    candidate = candidates[track_index]
                    truth = future_matches[det_index]
                    prior = candidate['ekf'].x[:2].copy()
                    posterior = copy.deepcopy(candidate['ekf'])
                    try:
                        posterior.update(xy[det_index])
                    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                        continue
                    # Human annotation is used only below for offline scoring.
                    current_truth = current_matches.get(track_index)
                    rows[gate].append(dict(
                        scene=scene, current_token=infos[current]['token'],
                        next_token=infos[future]['token'], class_id=int(labels[det_index]),
                        detection_score=float(scores[det_index]),
                        innovation_m=float(np.linalg.norm(xy[det_index] - prior)),
                        detection_error_m=float(np.linalg.norm(xy[det_index] - gt_xy[truth])),
                        prior_error_m=float(np.linalg.norm(prior - gt_xy[truth])),
                        posterior_error_m=float(np.linalg.norm(posterior.x[:2] - gt_xy[truth])),
                        current_gt_instance=(int(curr_gt_ids[current_truth])
                                             if current_truth is not None else None),
                        next_gt_instance=int(gt_ids[truth])))
    summary = dict(protocol='decoded_evaluation_detections_proxy',
                   limitation='Quality-adjusted eval scores differ from training raw logits; '
                              'not an exact replay of isolated teacher or planning Top-K.',
                   results=str(args.results.resolve()), config=str(args.config.resolve()),
                   annotations=str(args.annotations.resolve()), scenes=len(selected),
                   history_threshold=cfg['ekf_detection_threshold'],
                   next_threshold=cfg['PSEUDO_LABEL_THRESHOLD'],
                   gates={str(gate): describe(rows[gate], counts[gate]) for gate in args.gates})
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    for gate in args.gates:
        if not rows[gate]:
            continue
        with (args.output_dir / f'pairs_gate_{gate:g}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[gate][0]))
            writer.writeheader()
            writer.writerows(rows[gate])
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
