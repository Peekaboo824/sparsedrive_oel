#!/usr/bin/env python3
"""Read-only FP32 forward/backward probe with an active V2 posterior sample.

No optimizer or checkpoint save. It uses validation GT only because the existing
model's normal forward_train computes Map/Planning losses; the EKF still receives
only model detections. Use a fresh --output-file for each run.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets import NuScenes3DDataset


def gradient_norm(module):
    values = [p.grad.detach().float().square().sum() for p in module.parameters()
              if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--index', type=int, default=1711)
    parser.add_argument('--output-file', type=Path, required=True)
    args = parser.parse_args()
    if args.output_file.exists():
        raise FileExistsError('Refusing to overwrite ' + str(args.output_file))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg = Config.fromfile(str(args.config))
    cfg.data.train.ann_file = str(args.annotations)
    dataset = NuScenes3DDataset(**{k: v for k, v in cfg.data.train.items() if k != 'type'})
    for info in dataset.data_infos:
        path = info['lidar_path']
        if not Path(path).exists() and '/samples/' in path:
            info['lidar_path'] = str(ROOT / 'data/nuscenes/samples' /
                                      path.split('/samples/', 1)[1])
    model = build_detector(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=False)
    model.cuda().train()
    model.head.det_head.instance_bank.reset()
    model.head.map_head.instance_bank.reset()
    model.head.motion_plan_head.instance_queue.reset()
    sample = dataset[args.index]
    batch = scatter(collate([sample], samples_per_gpu=1), [0])[0]
    model.zero_grad(set_to_none=True)
    losses = model.forward_train(**batch)
    loss_dyn = losses['loss_dyn']
    loss_dyn.backward()
    report = dict(index=args.index,
                  current_token=dataset.data_infos[args.index]['token'],
                  checkpoint=str(args.checkpoint.resolve()),
                  config=str(args.config.resolve()),
                  loss_evo=float(losses['loss_evo'].detach()),
                  loss_dyn=float(loss_dyn.detach()),
                  dynamics_diagnostics=model.dynamics_diagnostics,
                  gradient_norms=dict(backbone=gradient_norm(model.img_backbone),
                                      neck=gradient_norm(model.img_neck),
                                      detection=gradient_norm(model.head.det_head),
                                      motion_planning=gradient_norm(model.head.motion_plan_head)),
                  note='FP32 single-sample validation forward/backward, no optimizer step; '
                       'not a numerical replay of FP16 DDP training.')
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in ('index','loss_evo','loss_dyn','gradient_norms')}, indent=2))
    print('matched_dyn_count', report['dynamics_diagnostics']['matched_dyn_count'])


if __name__ == '__main__':
    main()
