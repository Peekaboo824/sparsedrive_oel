#!/usr/bin/env python
"""Full native unchanged-parameter replays on preselected warmed-up frames.

One GT-valid frame per scene is selected by a token-seeded RNG before looking
at model outputs, with two real prior frames. Two complete forward replays
include image extraction; the comparison baseline is the frozen full-set arm.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_full_validation as full
import runtime as rt
import numpy as np
import torch


def run(worker):
    cfg = full.setup(HERE/'noise_replay'/('worker%d' % worker))
    plan = json.loads((HERE/'evaluation_plan.json').read_text())
    manifest = list(csv.DictReader(open(HERE/'validation_manifest.csv')))
    val = rt.dataset(cfg, 'val')
    net = rt.model(cfg).eval()
    dest = HERE/'noise_replay/scene_outputs'
    dest.mkdir(exist_ok=True, parents=True)
    scenes = plan['worker_scenes'][worker]
    selections = []
    for scene in scenes:
        indices = plan['scene_indices'][scene]
        choices = [i for i in indices if manifest[i]['valid_3s_GT'] == 'True'
                   and int(manifest[i]['n_warmup_frames']) == 2]
        assert choices
        rng = np.random.RandomState(rt.SEED + int(hashlib.sha256(scene.encode()).hexdigest()[:6], 16))
        index = int(rng.choice(choices))
        selections.append(dict(scene_token=scene, dataset_index=index,
                               sample_token=manifest[index]['sample_token'], n_warmup_frames=2))
    full.write_json(HERE/'noise_replay'/('selection_worker%d.json' % worker), selections)
    # Work from any completed scene; do not block on an unfinished earlier scene.
    todo = list(selections)
    completed = 0
    with torch.no_grad():
        while todo:
            available = [r for r in todo if (HERE/'results/scene_outputs'/(r['scene_token']+'.npz')).exists()]
            if not available:
                time.sleep(5)
                continue
            for selection in available:
                scene, index = selection['scene_token'], selection['dataset_index']
                output = dest/(scene+'.json')
                if output.exists():
                    todo.remove(selection)
                    completed += 1
                    continue
                with np.load(HERE/'results/scene_outputs'/(scene+'.npz')) as z:
                    j = list(z['indices']).index(index)
                    assert str(z['sample_tokens'][j]) == selection['sample_token']
                    base_raw = z['raw_logits'][0, j].copy()
                    base_post = z['post_logits'][0, j].copy()
                    base_xy = z['planning'][0, j].copy()
                indices = [index-2, index-1, index]
                assert all(val.data_infos[i]['scene_token'] == scene for i in indices)
                inputs = [full.current_input(val, i) for i in indices]
                gt = val.data_infos[index]['gt_ego_fut_trajs'].cumsum(0)
                def errors(xy):
                    err = np.linalg.norm(xy-gt[None], axis=-1)
                    return np.stack([err[:, :k].mean(-1) for k in [2, 4, 6]], -1).astype(float).mean(-1)
                be = errors(base_xy)
                oracle = int(be.argmin())
                def margin(logits):
                    return float(logits[oracle]-np.delete(logits, oracle).max())
                rows = []
                for repeat in range(2):
                    record = full.episode(net, inputs, None, indices, 2, val, direct=True)
                    raw, post = record['raw_logits'], record['post_logits']
                    er = errors(record['planning'])
                    rows.append(dict(sample_token=selection['sample_token'], scene_token=scene,
                        scenario=manifest[index]['scenario'], repeat=repeat+1, n_warmup_frames=2,
                        raw_logit_Linf_difference=float(np.abs(raw-base_raw).max()),
                        fixed_margin_difference=margin(raw)-margin(base_raw),
                        candidate_xy_Linf_difference_m=float(np.abs(record['planning']-base_xy).max()),
                        raw_regret_difference_m=float(er[raw.argmax()]-er.min()-(be[base_raw.argmax()]-be.min())),
                        raw_mode_changed=int(raw.argmax() != base_raw.argmax()),
                        post_mode_changed=int(post.argmax() != base_post.argmax())))
                full.write_json(output, rows)
                todo.remove(selection)
                completed += 1
                print('WARMED NO-UPDATE REPLAY', worker, completed, '/', len(scenes), scene, flush=True)
                del inputs
                rt.reset_memory(net)
                gc.collect()
            full.write_json(HERE/'noise_replay'/('progress_worker%d.json' % worker),
                            dict(completed_scenes=completed, total_scenes=len(scenes), finished=not todo))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, choices=[0, 1], required=True)
    run(parser.parse_args().worker)
