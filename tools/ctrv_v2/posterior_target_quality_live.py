#!/usr/bin/env python3
"""Read-only small GPU probe of the actual V2 raw-detector posterior path."""
import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets import NuScenes3DDataset
from projects.mmdet3d_plugin.models.dynamics import posterior
from posterior_target_quality_offline import ground_truth, match_truth, transform


def select_indices(dataset, count, cfg):
    scenes = defaultdict(list)
    for index, info in enumerate(dataset.data_infos):
        scenes[info['scene_token']].append(index)
    eligible = []
    for scene, indices in sorted(scenes.items()):
        for offset in range(4, len(indices) - 1):
            index, next_index = indices[offset:offset + 2]
            dt = (dataset.data_infos[next_index]['timestamp'] -
                  dataset.data_infos[index]['timestamp']) / 1e6
            if abs(dt - cfg['ekf_motion_step_seconds']) <= cfg['ekf_time_tolerance']:
                eligible.append(index)
                break
    if len(eligible) < count:
        raise ValueError(f'Only {len(eligible)} scenes have eligible 5-frame history')
    return [eligible[i] for i in np.linspace(0, len(eligible) - 1, count, dtype=int)]


def reset(model):
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--annotations', type=Path,
                        default=ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=12)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Refusing to overwrite ' + str(args.output_dir))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = Config.fromfile(str(args.config))
    cfg.data.train.ann_file = str(args.annotations)
    dataset = NuScenes3DDataset(**{key: value for key, value in cfg.data.train.items()
                                   if key != 'type'})
    for info in dataset.data_infos:
        path = info['lidar_path']
        if not Path(path).exists() and '/samples/' in path:
            info['lidar_path'] = str(ROOT / 'data/nuscenes/samples' /
                                     path.split('/samples/', 1)[1])
    indices = select_indices(dataset, args.samples, cfg.model.evo_cfg)
    model = build_detector(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=False)
    model.cuda().train()
    original_associate = posterior.associate
    class_ids = {name: i for i, name in enumerate(cfg.class_names)}
    vehicle_ids = np.asarray(cfg.model.evo_cfg.dynamics_vehicle_class_ids)
    rows = []
    for index in indices:
        reset(model)
        sample = dataset[index]
        batch = scatter(collate([sample], samples_per_gpu=1), [0])[0]
        current = dataset.data_infos[index]
        following = dataset.data_infos[index + 1]
        truth_xy, truth_labels, _ = ground_truth(
            following, transform(following), class_ids, vehicle_ids)
        record = dict(index=index, current_token=current['token'],
                      next_token=following['token'], scene=current['scene_token'],
                      associated_9_21=0, associated_5_99=0, removed_by_gate=0,
                      verified=0, posterior_better=0,
                      detection_error_sum_m=0., prior_error_sum_m=0.,
                      posterior_error_sum_m=0.)

        def capture(xy, labels, candidates, gate, max_distance):
            matches_old = original_associate(xy, labels, candidates, 9.21, max_distance)
            matches_new = original_associate(xy, labels, candidates, 5.99, max_distance)
            record['associated_9_21'] = len(matches_old)
            record['associated_5_99'] = len(matches_new)
            record['removed_by_gate'] = len(set(matches_old) - set(matches_new))
            record['raw_next_detection_count'] = len(xy)
            record['gt_vehicle_count'] = len(truth_xy)
            if len(xy) and len(truth_xy):
                distances = np.linalg.norm(xy[:, None] - truth_xy[None], axis=2)
                record['gt_nearest_any_class_m'] = float(distances.min())
                valid_classes = labels[:, None] == truth_labels[None]
                record['gt_nearest_same_class_m'] = (
                    float(distances[valid_classes].min()) if valid_classes.any() else None)
                record['next_detection_xy0'] = xy[0].tolist()
                record['gt_xy0'] = truth_xy[0].tolist()
            assignment = match_truth(xy, labels, truth_xy, truth_labels)
            record['next_detection_gt_matches'] = len(assignment)
            nearest = []
            for observation, _ in matches_old:
                candidates_gt = truth_xy[truth_labels == labels[observation]]
                if len(candidates_gt):
                    nearest.append(float(np.linalg.norm(candidates_gt - xy[observation], axis=1).min()))
            record['associated_same_class_gt_nearest_m'] = nearest
            record['associated_within_2m_count'] = sum(v <= 2 for v in nearest)
            record['associated_within_4m_count'] = sum(v <= 4 for v in nearest)
            for observation, candidate_index in matches_old:
                if observation not in assignment:
                    continue
                ekf = candidates[candidate_index]['ekf']
                prior = ekf.x[:2].copy()
                post = copy.deepcopy(ekf)
                try:
                    post.update(xy[observation])
                except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                    continue
                truth = truth_xy[assignment[observation]]
                det_error = float(np.linalg.norm(xy[observation] - truth))
                post_error = float(np.linalg.norm(post.x[:2] - truth))
                record['verified'] += 1
                record['posterior_better'] += int(post_error < det_error)
                record['detection_error_sum_m'] += det_error
                record['prior_error_sum_m'] += float(np.linalg.norm(prior - truth))
                record['posterior_error_sum_m'] += post_error
            return original_associate(xy, labels, candidates, gate, max_distance)

        with patch.object(posterior, 'associate', side_effect=capture):
            with torch.no_grad():
                losses = model.forward_train(**batch)
        record['loss_evo'] = float(losses['loss_evo'])
        record['loss_dyn'] = float(losses['loss_dyn'])
        record['posterior_candidate_count'] = int(
            model.dynamics_diagnostics.get('posterior_candidate_count', 0))
        rows.append(record)
        if len(rows) % 10 == 0:
            print(f"PROGRESS {len(rows)}/{len(indices)}", flush=True)
        del batch, sample, losses
        torch.cuda.empty_cache()
    total = {key: sum(row.get(key, 0) for row in rows)
             for key in ('associated_9_21', 'associated_5_99', 'removed_by_gate',
                         'verified', 'posterior_better', 'detection_error_sum_m',
                         'prior_error_sum_m', 'posterior_error_sum_m',
                         'next_detection_gt_matches', 'associated_within_2m_count',
                         'associated_within_4m_count')}
    count = total['verified']
    for key in ('detection_error_sum_m', 'prior_error_sum_m', 'posterior_error_sum_m'):
        total[key.replace('_sum_m', '_mean_m')] = total[key] / count if count else None
    total['posterior_better_fraction'] = total['posterior_better'] / count if count else None
    report = dict(protocol='actual_raw_detector_training_path_validation_samples',
                  samples=len(rows), checkpoint=str(args.checkpoint.resolve()),
                  config=str(args.config.resolve()), total=total, per_sample=rows,
                  limitation='FP32 train-mode validation mini-batches differ from the original FP16 DDP stream. '
                             'The existing model training forward receives its usual map/planning/denoising GT; '
                             'EKF association and update use only model detections, and no backward or optimizer step occurs.')
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(report, indent=2))
    print('TOTAL', json.dumps(total), flush=True)


if __name__ == '__main__':
    main()
