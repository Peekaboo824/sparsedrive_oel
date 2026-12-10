"""Token-align new exports, evaluate unchanged native PlanningMetric, audit replay."""
from common import *
import ast
import numpy as np
import torch
from mmcv import Config
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric
from analyze import load

def trigger_reference(raw, command):
    """Execute the actual trigger assignment AST from the existing source file."""
    source = ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py'
    tree = ast.parse(source.read_text())
    fun = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='get_evo_loss')
    branch = next(n for n in ast.walk(fun) if isinstance(n,ast.If) and
                  isinstance(n.test,ast.Compare) and ast.dump(n.test).find('gt_ego_fut_cmd')>=0)
    nodes = branch.body[:5]
    assert all(isinstance(n,ast.Assign) for n in nodes)
    ns = dict(torch=torch, data_t={'gt_ego_fut_cmd':torch.nn.functional.one_hot(torch.tensor([command]),3)},
              b=0, reshaped_scores=torch.tensor(raw))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    return float(ns['entropy'])

def main():
    torch.set_num_threads(1)
    parts = [dict(np.load(OUT/('export_rank%d.npz'%rank))) for rank in [0,1]]
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tokens = data['sample_token'].tolist()
    assert len(tokens)==len(set(tokens))==3727
    assert data['raw_logits'].shape==(3727,3,6)
    assert np.isfinite(data['raw_logits']).all()
    assert np.isfinite(data['final_planning']).all()
    assert np.isfinite(data['planning_entropy']).all()
    cfg = Config.fromfile(str(CONFIG))
    ds = build_dataset(cfg.data.test.eval_config)
    infos = {i['token']:(j,i) for j,i in enumerate(ds.data_infos)}
    assert set(tokens)==set(infos)
    assert len(infos)==len(ds.data_infos)
    assert all(info['map_location']=='boston-seaport' for _,info in infos.values())
    original = load(CASE/'zeroshot_compact_v3.pkl')
    assert original['input_signature']['result_bytes']==RESULT.stat().st_size
    assert original['input_signature']['result_mtime_ns']==RESULT.stat().st_mtime_ns
    original_samples = original['samples']
    # Verify stored-token mappings against the full saved identity audit.
    for row in original['audit']:
        if row['status']=='unique_pose_fingerprint':
            assert original_samples[row['sample_token']]['result_index']==row['result_index']
    native = PlanningMetric()
    rows, excluded, crosscheck = [], [], []
    l2_arrays, collision_arrays, kept, gt_paths = [], [], [], []
    max_ref_error, max_f64_error = 0.,0.
    for n,t in enumerate(tokens):
        index,info = infos[t]
        assert int(data['dataset_index'][n])==index
        assert data['scene_token'][n]==info['scene_token']
        assert int(data['timestamp'][n])==info['timestamp']
        command = int(np.argmax(info['gt_ego_fut_cmd']))
        assert int(data['command'][n])==command
        assert np.any(np.all(data['planning'][n,command]==data['final_planning'][n],axis=(1,2))), t
        # Run trigger code on every frame, keeping epsilon and precision.
        ref = trigger_reference(data['raw_logits'][n], command)
        h = float(data['planning_entropy'][n])
        max_ref_error = max(max_ref_error,abs(h-ref))
        assert abs(h-ref)<2e-6, (t,h,ref)
        scores = data['raw_logits'][n,command].astype(np.float64)
        probs = np.exp(scores-scores.max()); probs /= probs.sum()
        hf64 = float(-(probs*np.log(probs+1e-9)).sum())
        max_f64_error = max(max_f64_error,abs(h-hf64))
        assert (h>.2)==(ref>.2)
        if t in original_samples:
            old = original_samples[t]
            crosscheck.append(dict(sample_token=t,scene_token=info['scene_token'],
                 original_result_index=old['result_index'],
                 final_plan_max_abs_m=float(np.abs(data['final_planning'][n]-old['final_planning']).max()),
                 candidate_max_abs_m=float(np.abs(data['planning'][n]-old['planning']).max()),
                 post_score_max_abs=float(np.abs(data['planning_score'][n]-old['planning_score']).max())))
        if not np.asarray(info['gt_ego_fut_masks']).all():
            excluded.append(dict(sample_token=t,scene_token=info['scene_token'],reason='incomplete_3s_GT',planning_entropy=h))
            continue
        gt = torch.tensor(info['gt_ego_fut_trajs']).cumsum(0).unsqueeze(0)
        if not torch.isfinite(gt).all():
            raise ValueError('nonfinite valid GT '+t)
        pred = torch.tensor(data['final_planning'][n]).unsqueeze(0)
        ann = ds.get_ann_info(index)
        futures = [torch.tensor(np.asarray(b)).unsqueeze(0) for b in ann['fut_boxes']]
        assert len(futures)==6 and all(torch.isfinite(b).all() for b in futures)
        native.reset()
        native.update(pred.clone(),gt.clone(),torch.ones_like(gt),futures)
        value = native.compute()
        errors = value['L2'].numpy()
        collision = value['obj_box_col'].numpy()
        assert np.isfinite(errors).all() and np.isfinite(collision).all()
        avg = lambda v:float(np.mean([v[:k].mean() for k in [2,4,6]]))
        row = dict(sample_token=t,scene_token=info['scene_token'],dataset_index=index,
                   timestamp=int(info['timestamp']),planning_entropy=h,
                   avg_planning_l2=avg(errors),avg_collision=avg(collision),
                   avg_collision_pct=avg(collision)*100,
                   entropy_quantile='',whether_triggered=h>.2,command=command)
        for seconds in [1,2,3]:
            row['planning_l2_%ds'%seconds]=float(errors[:seconds*2].mean())
            row['collision_%ds'%seconds]=float(collision[:seconds*2].mean())
        for k,score in enumerate(data['raw_logits'][n,command]): row['raw_logit_%d'%k]=float(score)
        rows.append(row);l2_arrays.append(errors);collision_arrays.append(collision)
        kept.append(n);gt_paths.append(gt.numpy()[0])
        if n%300==0: print('Native metric',n,'/',len(tokens),flush=True)
    assert len(rows)==3163 and len(excluded)==564
    write_csv(OUT/'per_sample_metrics_unbinned.csv', rows)
    write_csv(OUT/'excluded_samples.csv',excluded)
    write_csv(OUT/'original_result_replay_crosscheck.csv',crosscheck)
    native_cache = {k:data[k][kept] for k in data}
    native_cache.update(l2_per_step=np.asarray(l2_arrays),collision_per_step=np.asarray(collision_arrays),gt_planning=np.asarray(gt_paths))
    np.savez_compressed(OUT/'aligned_native_metrics.npz',**native_cache)
    errors = np.array([r['final_plan_max_abs_m'] for r in crosscheck])
    # Independently validate the reused historical per-frame metric table wherever
    # this forward produced byte-identical trajectories.
    old_metrics = {r['sample_token']:r for r in csv.DictReader(open(CASE/'scenario_experiments/per_frame_planning.csv'))}
    replay = {r['sample_token']:r for r in crosscheck}
    checks=[]
    for r in rows:
        if r['sample_token'] in old_metrics and replay[r['sample_token']]['final_plan_max_abs_m']==0:
            old = old_metrics[r['sample_token']]
            assert abs(r['avg_planning_l2']-float(old['zeroshot_Avg_L2_m']))<2e-6
            assert abs(r['avg_collision_pct']-float(old['zeroshot_Avg_Collision_pct']))<2e-5
            checks.append(r['sample_token'])
    summary = dict(n_input=3727,n_valid=3163,n_excluded_incomplete_GT=564,n_scenes=len(set(r['scene_token'] for r in rows)),
                   n_missing_logits=0,n_nonfinite_logits=0,n_nonfinite_metric=0,n_duplicate_tokens=0,
                   trigger_ast_reference_max_abs_error=max_ref_error,entropy_float64_max_abs_error=max_f64_error,
                   n_original_identity_matches=len(crosscheck),n_replayed_plans_exact=int((errors==0).sum()),
                   n_replayed_plans_within_1mm=int((errors<=.001).sum()),max_original_plan_difference_m=float(errors.max()),
                   median_original_plan_difference_m=float(np.median(errors)),
                   n_byte_identical_trajectories_with_independent_old_metric_parity=len(checks),
                   all_input_trigger_fraction=float((data['planning_entropy']>.2).mean()),
                   metric_source=record(ROOT/'projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py'),
                   primary_pairing='Entropy and actual final trajectory from the SAME new native inference call, joined to GT by pipeline sample token. Original outputs crosschecked by independently verified pose-fingerprint token map; never positional zip.',
                   metric='Unmodified PlanningMetric.update/compute on each complete-GT frame. Avg = mean of cumulative 1s/2s/3s means. Collision = obj_box_col with native GT-collision masking and box geometry.')
    write_json(OUT/'evaluation_audit.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
