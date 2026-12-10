#!/usr/bin/env python
"""Full-set extension of the recorded, native single-Evo-step diagnostic.

Original code, checkpoints, nine-frame outputs and configs are read-only.
Image features are cached per scene/parameter condition in eval mode; every
evaluation episode still resets all temporal caches and replays <=2 warmups.
No temporal state, extracted feature or parameter update is shared across arms.
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import runtime as rt
import numpy as np
import torch
import cv2
from mmcv.parallel import DataContainer

SEED = rt.SEED
ARMS = ['no_update', 'evo_trial0', 'evo_trial1', 'evo_trial2']
INPUT_KEYS = ['img', 'timestamp', 'projection_mat', 'image_wh', 'ego_status',
              'gt_ego_fut_cmd', 'img_metas']


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(str(tmp), str(path))


def csvwrite(path, rows):
    with open(path, 'w') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(folder):
    folder.mkdir(exist_ok=True, parents=True)
    rt.OUT = folder  # config() dumps only into this NEW experiment directory.
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    torch.cuda.set_per_process_memory_fraction(.15, 0)
    rt.seed()
    return rt.config()


def prepare():
    cfg = setup(HERE / 'preparation')
    train = rt.dataset(cfg, 'train')
    val = rt.dataset(cfg, 'val')
    overlap = {i['scene_token'] for i in train.data_infos} & {
        i['scene_token'] for i in val.data_infos}
    assert not overlap
    labels = {r['sample_token']: r for r in csv.DictReader(open(
        rt.CASE / 'scenario_experiments/scenario_labels.csv'))}
    old_trials = json.loads((PARENT / 'training_samples.json').read_text())
    original_labels = set(labels)
    missing = [(j, i) for j, i in enumerate(val.data_infos)
               if np.all(i['gt_ego_fut_masks']) and i['token'] not in labels]
    extra_labels = []
    if missing:
        sys.path.insert(0, str(rt.CASE/'scenario_experiments'))
        from road_geometry import RoadGeometry
        geometry = RoadGeometry(rt.ROOT)
        for index, info in missing:
            future = val.data_infos[index:index+7]
            assert len(future) == 7 and all(x['scene_token'] == info['scene_token'] for x in future)
            road = geometry.classify(np.asarray([x['ego2global_translation'][:2] for x in future]))
            row = dict(sample_token=info['token'], scene_token=info['scene_token'], **road)
            labels[info['token']] = row
            extra_labels.append(row)
    write_json(HERE/'additional_full_GT_road_labels.json', extra_labels)
    scene_indices, manifest = {}, []
    for index, info in enumerate(val.data_infos):
        scene_indices.setdefault(info['scene_token'], []).append(index)
        valid = bool(np.all(info['gt_ego_fut_masks']))
        label = labels.get(info['token'])
        assert valid == (label is not None), (index, valid)
        if label:
            assert label['scene_token'] == info['scene_token']
        warm = [k for k in range(max(0, index-2), index)
                if val.data_infos[k]['scene_token'] == info['scene_token']]
        manifest.append(dict(dataset_index=index, sample_token=info['token'],
                             scene_token=info['scene_token'], timestamp=int(info['timestamp']),
                             valid_3s_GT=valid,
                             in_original_comparison=info['token'] in original_labels,
                             scenario=label['scenario'] if label else 'not_evaluable',
                             warmup_indices=' '.join(map(str, warm)),
                             n_warmup_frames=len(warm)))
    assert len(val) == 3727 and sum(r['valid_3s_GT'] for r in manifest) == 3163
    assert sum(r['in_original_comparison'] for r in manifest) == 3159
    assert len({r['sample_token'] for r in manifest}) == len(val)
    csvwrite(HERE / 'validation_manifest.csv', manifest)
    # Greedy whole-scene allocation: both workers use identical saved gradients.
    workers, loads = [[], []], [0, 0]
    for scene, indices in sorted(scene_indices.items(), key=lambda x: -len(x[1])):
        worker = int(np.argmin(loads))
        workers[worker].append(scene)
        loads[worker] += len(indices)
    protected = [rt.CHECKPOINT, rt.CASE/'checkpoint_metadata.json',
                 PARENT/'training_samples.json', PARENT/'validation_outputs.pt',
                 PARENT/'runtime.py', PARENT/'run_diagnostic.py',
                 rt.CASE/'scenario_experiments/scenario_labels.csv',
                 rt.ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl']
    protected += list((rt.ROOT/'projects/mmdet3d_plugin/models').rglob('*.py'))
    protected += list((rt.ROOT/'projects/mmdet3d_plugin/datasets').rglob('*.py'))
    audit = {str(p): dict(sha256=rt.digest(p), size=p.stat().st_size,
                         mtime_ns=p.stat().st_mtime_ns) for p in protected}
    write_json(HERE/'input_manifest.json', audit)
    draw = rt.CASE/'scenario_experiments/mode_selection/draw_fig.py'
    (HERE/'draw_fig_before.py').write_bytes(draw.read_bytes())
    protocol = dict(
        checkpoint=str(rt.CHECKPOINT), source_checkpoint_role='Common source-domain initialization, not final adapted OEL weights',
        n_input_frames=len(val), n_valid_GT_frames=3163, n_original_matched_frames=3159,
        n_additional_valid_GT_frames=len(extra_labels), n_validation_scenes=len(scene_indices),
        road_counts={c: sum(r['scenario'] == c for r in manifest)
                     for c in ['Straight', 'Curved', 'Intersection']},
        train_val_scene_overlap=0, arms=ARMS, training_directions=3,
        lr=float(cfg.optimizer.lr), backbone_lr_multiplier=.1,
        evo_loss_weight=float(cfg.model.evo_cfg.loss_weight),
        update='One stateless SGD Evo-only step; no momentum, weight decay or clipping; independently reset to identical source parameters and buffers',
        training_pairs='Exactly the three tokens/indices/seeds in ../training_samples.json; gradients computed once and shared byte-identically by both workers',
        validation='Batch size 1, FP32, TF32 off; reset temporal states for each current frame, replay its previous up to 2 same-scene frames. Scene-start frames use 0 or 1 available warmups. No cross-scene warmup',
        feature_cache='Eval-only current-image backbone/FPN features computed once per frame and arm and cached in CPU RAM per scene. Native heads are freshly replayed for every episode; no head-output or temporal-cache reuse. Direct-vs-cached numerical checks recorded',
        GT='Planning human-derived ego GT from dataset infos, cumulatively decoded once; no detection/motion GT enters inference or Evo gradient; GT-best only evaluated after inference',
        planning_metric='Avg L2 = mean(prefix mean L2 at first 2, 4, 6 half-second points); six candidates in actual navigation-command branch',
        primary_margin='Raw logit of baseline minimum-Avg-L2 mode minus max raw logit of other modes; baseline oracle index fixed across arms',
        primary_aggregation='Average 3 update directions per validation frame, then frame-weighted scene-cluster bootstrap; common fixed baseline; report each training direction separately',
        confidence_intervals='95% percentile scene-cluster bootstrap, 10000 replicates, seed 0, identical draws for baseline/Evo and paired delta; training directions treated as three fixed interventions, not independent validation scenes',
        numerical_replay='Two extra unchanged-parameter replays of one preselected valid frame per scene; compare scores, fixed margins and regret to baseline',
        collision_rescore=True, correct_ego_box_offset=False,
        draw_fig_cohort='Original 3159 reliably matched comparison tokens, to keep panels (a)-(d) on the same cohort; full 3163 valid GT cohort separately reported and plotted',
        limitation='Full validation coverage of three local single-step training interventions; not full-dataset adaptation training, not final OEL-vs-Planning-only checkpoint comparison',
        original_nine_frame_protocol=str(PARENT/'protocol.json'), seed=SEED)
    write_json(HERE/'protocol.json', protocol)
    plan = dict(scene_indices=scene_indices, worker_scenes=workers,
                worker_frames=loads, input_manifest_sha256=rt.digest(HERE/'input_manifest.json'))
    write_json(HERE/'evaluation_plan.json', plan)
    print('FULL VALIDATION PLAN', json.dumps(protocol), flush=True)
    net = rt.model(cfg)
    initial = rt.cpu(net.state_dict())
    from run_diagnostic import train_gradients
    gradients_dir = HERE/'training_gradients'
    gradients_dir.mkdir(exist_ok=True)
    records = []
    for old in old_trials:
        trial, index = old['trial'], old['dataset_index']
        assert train.data_infos[index]['token'] == old['sample_token']
        assert train.data_infos[index+1]['token'] == old['next_sample_token']
        result, gplan, gevo, pp, gg, extra = train_gradients(
            net, initial, rt.batch(train, index), trial)
        assert result['status'] == 'valid'
        assert result['n_matched_agents'] == old['n_matched_agents']
        result.update(sample_token=old['sample_token'], dataset_index=index,
                      scene_token=old['scene_token'], historical_raw_evo=old['raw_evo'])
        path = gradients_dir/('trial%d.pt' % trial)
        torch.save(dict(evo_gradients=gevo, info=result), str(path))
        result['gradient_file_sha256'] = rt.digest(path)
        records.append(result)
        print('SAVED EVO DIRECTION', trial, json.dumps(result), flush=True)
        del gplan, gevo, pp, gg, extra
        gc.collect()
        torch.cuda.empty_cache()
    write_json(HERE/'training_replay.json', records)
    print('PREPARATION COMPLETE', flush=True)


def current_input(ds, index):
    # Same native deterministic test pipeline as ds[index], skipping unused next image.
    rt.seed(SEED + index)
    info = ds.get_data_info(index)
    info['aug_config'] = ds.get_augmentation()
    value = ds.pipeline(info)
    # Native __getitem__ wraps these bare numpy arrays after its pipeline.
    for key in ['projection_mat', 'image_wh']:
        if key in value and not isinstance(value[key], DataContainer):
            value[key] = DataContainer(torch.tensor(value[key]), stack=True, pad_dims=None)
    value = {k: value[k] for k in INPUT_KEYS if k in value}
    return rt.collate([value], samples_per_gpu=1)


def gpu_copy(value):
    if torch.is_tensor(value):
        return value.cuda()
    if isinstance(value, list):
        return [gpu_copy(x) for x in value]
    if isinstance(value, tuple):
        return tuple(gpu_copy(x) for x in value)
    if isinstance(value, dict):
        return {k: gpu_copy(v) for k, v in value.items()}
    return value


def extract_record(net, outs, data, info):
    cmd = int(np.argmax(info['gt_ego_fut_cmd']))
    raw = outs[3]['classification'][-1].reshape(1, 3, 6)
    candidates = outs[3]['prediction'][-1].reshape(1, 3, 6, 6, 2).cumsum(-2)
    decoder = net.head.motion_plan_head.planning_decoder
    assert decoder.use_rescore and not decoder.correct_ego_box_offset
    post, final = decoder.select(outs[0], outs[2], raw, candidates, data)
    r = raw[0, cmd].cpu().numpy().copy()
    p = post[0, cmd].cpu().numpy().copy()
    xy = candidates[0, cmd].cpu().numpy().copy()
    assert np.max(np.abs(final[0].cpu().numpy() - xy[p.argmax()])) < 1e-6
    return dict(raw_logits=r, post_logits=p, planning=xy,
                max_detection_confidence=np.array(float(outs[0]['classification'][-1].sigmoid().max())),
                n_rescore_penalized_modes=np.array(int((p < r-900).sum())))


def episode(net, inputs, features, indices, position, ds, direct=False):
    index = indices[position]
    rt.reset_memory(net)
    rt.seed(SEED + index)
    outs = data = None
    for j in range(max(0, position-2), position+1):
        data = rt.scatter(inputs[j], [0])[0]
        if direct:
            outs, _ = rt.forward(net, data)
        else:
            outs = net.head(gpu_copy(features[j]), data)
    record = extract_record(net, outs, data, ds.data_infos[index])
    del outs, data
    return record


def infer(worker, smoke=False, partition=0, partitions=1):
    dest = HERE/('smoke' if smoke else 'results')
    worker_name = 'worker%d_part%d' % (worker, partition)
    folder = dest/worker_name
    cfg = setup(folder)
    plan = json.loads((HERE/'evaluation_plan.json').read_text())
    manifest = list(csv.DictReader(open(HERE/'validation_manifest.csv')))
    val = rt.dataset(cfg, 'val')
    net = rt.model(cfg)
    initial = rt.cpu(net.state_dict())
    from run_diagnostic import apply_step
    replay = json.loads((HERE/'training_replay.json').read_text())
    gradients = []
    for trial in range(3):
        path = HERE/'training_gradients'/('trial%d.pt' % trial)
        assert rt.digest(path) == replay[trial]['gradient_file_sha256']
        gradients.append(torch.load(str(path), map_location='cpu')['evo_gradients'])
    scenes = plan['worker_scenes'][worker][partition::partitions]
    if smoke:
        scenes = scenes[:1]
    outputs = dest/'scene_outputs'
    outputs.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(((HERE/'protocol.json').read_text() +
                (HERE/'training_replay.json').read_text()).encode()).hexdigest()
    t0 = time.time()
    done = 0
    checks = []
    expected = sum(len(plan['scene_indices'][s]) for s in scenes)
    def progress(scene='', arm='', phase='', completed=False):
        obj = dict(worker=worker, partition=partition, partitions=partitions,
                   physical_GPU=os.environ.get('CUDA_VISIBLE_DEVICES'),
                   scene=scene, arm=arm, phase=phase, completed_frames=done,
                   expected_frames=expected, elapsed_s=time.time()-t0,
                   finished=completed, peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        write_json(dest/('progress_'+worker_name+'.json'), obj)
        print('PROGRESS', json.dumps(obj), flush=True)
    with torch.no_grad():
        for scene in scenes:
            indices = plan['scene_indices'][scene]
            path = outputs/(scene+'.npz')
            if path.exists():
                with np.load(path) as z:
                    assert str(z['signature']) == signature
                    assert list(z['indices']) == indices and list(z['arms']) == ARMS
                done += len(indices)
                continue
            progress(scene, phase='load_scene_inputs')
            inputs = [current_input(val, index) for index in indices]
            reference = rt.batch(val, indices[0], on_gpu=False)
            for key in ['img', 'projection_mat', 'timestamp', 'image_wh', 'gt_ego_fut_cmd', 'ego_status']:
                if key not in inputs[0]:
                    continue
                a, b = inputs[0][key], reference[key]
                if hasattr(a, 'data') and not torch.is_tensor(a):
                    a, b = a.data[0], b.data[0]
                assert np.array_equal(np.asarray(a), np.asarray(b)), key
            del reference
            valid_positions = [j for j, index in enumerate(indices)
                               if manifest[index]['valid_3s_GT'] == 'True']
            check_position = valid_positions[0] if valid_positions else 0
            by_arm = []
            noise = []
            for ai, arm in enumerate(ARMS):
                apply_step(net, initial, {}, {} if ai == 0 else gradients[ai-1],
                           'no_update' if ai == 0 else 'evo_only',
                           cfg.optimizer.lr, cfg.model.evo_cfg.loss_weight)
                progress(scene, arm, 'extract_image_features')
                features = []
                for j, inp in enumerate(inputs):
                    data = rt.scatter(inp, [0])[0]
                    rt.seed(SEED + indices[j])
                    features.append(rt.cpu(net.extract_feat(data['img'], False, data)))
                    del data
                records = []
                for j in range(len(indices)):
                    records.append(episode(net, inputs, features, indices, j, val))
                    if j % 10 == 0:
                        progress(scene, arm, 'native_head_episodes_%d/%d' % (j+1, len(indices)))
                if ai == 0:
                    for repeat in range(2):
                        record = episode(net, inputs, features, indices, check_position, val, direct=True)
                        noise.append(record)
                    base = records[check_position]
                    checks.append(dict(scene_token=scene,
                        sample_token=val.data_infos[indices[check_position]]['token'],
                        pipeline_exact_equal=True,
                        cached_vs_direct_raw_logit_max_abs=float(np.abs(base['raw_logits']-noise[0]['raw_logits']).max()),
                        cached_vs_direct_candidate_max_abs_m=float(np.abs(base['planning']-noise[0]['planning']).max())))
                    write_json(folder/'cache_pipeline_checks.json', checks)
                by_arm.append(records)
                del features
                rt.reset_memory(net)
                gc.collect()
                torch.cuda.empty_cache()
            arrays = {key: np.stack([np.stack([r[key] for r in records])
                       for records in by_arm]) for key in by_arm[0][0]}
            arrays.update(indices=np.asarray(indices), arms=np.asarray(ARMS),
                          sample_tokens=np.asarray([val.data_infos[i]['token'] for i in indices]),
                          scene_token=np.asarray(scene), signature=np.asarray(signature),
                          noise_position=np.asarray(check_position))
            arrays.update({'noise_'+key: np.stack([r[key] for r in noise]) for key in noise[0]})
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(str(tmp), **arrays)
            os.replace(str(tmp), str(path))
            done += len(indices)
            del inputs, by_arm, arrays, noise
            gc.collect()
            progress(scene, phase='scene_saved')
    assert done == expected
    progress(phase='complete', completed=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int, choices=[0, 1])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--partition', type=int, default=0)
    parser.add_argument('--partitions', type=int, default=1)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        assert args.worker is not None
        assert 0 <= args.partition < args.partitions
        infer(args.worker, args.smoke, args.partition, args.partitions)
