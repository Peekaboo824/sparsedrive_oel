#!/usr/bin/env python
"""Validate real gradient state partitions, update norms, GT metrics and integrity."""
import csv,json,math,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import OUT,ROOT,CASE,digest


def read(name):return list(csv.DictReader(open(OUT/name)))
def num(x):return float(x) if x not in ['',None] else 0.


def main():
    for p in OUT.glob('*.py'):compile(p.read_text(),str(p),'exec')
    protocol=json.loads((OUT/'protocol.json').read_text());trials=json.loads((OUT/'training_samples.json').read_text());manifest=json.loads((OUT/'validation_manifest.json').read_text())
    assert len(trials)==3 and len(manifest)==9 and sum(r['n_matched_agents'] for r in trials)==8
    assert len({r['scene_token'] for r in trials})==3 and len({r['scene_token'] for r in manifest})==9
    assert not {r['scene_token'] for r in trials}&{r['scene_token'] for r in manifest}
    for r in trials:
        assert r['status']=='valid' and r['raw_evo']>0 and r['raw_entropy']>.2 and r['n_matched_agents']>0
        assert r['pseudo_head_is_distinct_deepcopy'] and not r['pseudo_head_training'] and not r['pseudo_detection_requires_grad'] and not r['next_feature_requires_grad']
        for key in ['plan','evo']:
            s=r['pseudo_gradient_checks'][key];assert s['teacher_parameter_tensors_with_grad']==0 and not s['next_input_has_grad'] and not s['teacher_detection_has_grad_fn'] and s['all_pseudo_targets_detached']
    matches=read('evo_matches.csv');assert len(matches)==8
    for t in trials:
        rr=[r for r in matches if int(r['trial'])==t['trial']];assert len(rr)==t['n_matched_agents']
        assert abs(np.mean([float(r['L1_mean']) for r in rr])-t['raw_evo'])<1e-6
        for r in rr:assert np.linalg.norm([num(r['prediction_x'])-num(r['pseudo_x']),num(r['prediction_y'])-num(r['pseudo_y'])])<2
    params=read('parameter_gradients.csv');groups=read('module_gradients.csv');inventory=json.loads((OUT/'parameter_inventory.json').read_text())
    assert len(params)==3*len(inventory)
    byparam={(int(r['trial']),r['parameter']):r for r in params};assert len(byparam)==len(params)
    for r in params:
        trainable=r['trainable']=='True'
        for loss in ['plan','evo']:
            state=r[loss+'_state'];nnz=int(r[loss+'_nonzero_elements']);norm=r[loss+'_grad_norm']
            if not trainable:assert state=='frozen' and nnz==0
            elif state=='none':assert norm=='' and nnz==0
            elif state=='zero':assert float(norm)==0 and nnz==0
            else:assert state=='nonzero' and float(norm)>0 and nnz>0
            assert 0<=int(r[loss+'_above_1e12_elements'])<=nnz<=int(r['numel'])
        if r['gradient_cosine']!='':assert -1.0000001<=float(r['gradient_cosine'])<=1.0000001
        if '.plan_cls_branch.' in r['parameter']:assert r['evo_state']=='none' and r['plan_state'] in ['nonzero','zero']
    assert any(r['evo_state']=='zero' for r in params) and any(r['evo_state']=='none' for r in params) and any(r['evo_state']=='frozen' for r in params)
    for g in groups:
        rr=[r for r in params if r['trial']==g['trial'] and r['group']==g['group']]
        assert len(rr)==int(g['total_parameter_tensors'])
        for loss in ['plan','evo']:
            for state in ['none','zero','nonzero']:assert sum(r[loss+'_state']==state for r in rr)==int(g[loss+'_'+state+'_tensors'])
            square=sum(num(r[loss+'_grad_norm'])**2 for r in rr);assert np.isclose(math.sqrt(square),num(g[loss+'_grad_norm']),rtol=1e-12)
            if int(g['trainable_parameter_tensors']):assert abs(100*int(g[loss+'_nonzero_tensors'])/int(g['trainable_parameter_tensors'])-float(g[loss+'_nonzero_tensor_coverage_pct']))<1e-9
    updates=read('parameter_updates.csv');assert not any(r['arm']=='no_update' for r in updates)
    for r in updates:
        p=byparam[(int(r['trial']),r['parameter'])];assert p['trainable']=='True';a=num(p['plan_grad_norm']);b=num(p['evo_grad_norm']);dot=num(p['gradient_cosine'])*a*b
        if r['arm']=='plan_only':expected=a*float(r['lr'])
        elif r['arm']=='joint':expected=math.sqrt(max(0,a*a+.25*b*b+dot))*float(r['lr'])
        else:
            expected=.5*b*float(r['lr'])
            if r['arm']=='evo_shared_only':assert p['both_losses_reach_parameter']=='True'
            if r['arm']=='evo_motion_output_only':assert '.motion_reg_branch.' in r['parameter']
        assert np.isclose(expected,float(r['update_norm']),rtol=2e-6,atol=1e-12),(r['parameter'],expected,r['update_norm'])
        if r['arm'].startswith('evo'):assert '.plan_cls_branch.' not in r['parameter']
    raw=torch.load(OUT/'validation_outputs.pt',map_location='cpu');assert len(raw)==126
    keyed={(r['trial'],r['arm'],r['sample_token']):r for r in raw};assert len(keyed)==len(raw)
    # GT verification directly from original infos, and an explicit weighted form of Avg L2.
    sys.path.insert(0,str(CASE));from analyze import load
    infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={r['token']:r for r in infos}
    weights=np.array([11/36,11/36,5/36,5/36,1/18,1/18])
    metrics=read('validation_step_metrics.csv');assert len(metrics)==len(raw)
    for r in metrics:
        x=keyed[(int(r['trial']),r['arm'],r['sample_token'])];base=keyed[(int(r['trial']),'no_update',r['sample_token'])]
        assert np.array_equal(x['GT'],by[r['sample_token']]['gt_ego_fut_trajs'].cumsum(0));assert np.all(by[r['sample_token']]['gt_ego_fut_masks'])
        errors=(np.linalg.norm(x['planning'].astype(float)-x['GT'][None],axis=-1)*weights).sum(-1)
        assert np.allclose(errors,x['candidate_errors'],atol=1e-6)
        rawmode=int(x['raw_logits'].argmax());postmode=int(x['post_logits'].argmax());best=int(x['candidate_errors'].argmin());fixed=int(base['candidate_errors'].argmin())
        assert rawmode==int(r['raw_selected_mode']) and postmode==int(r['post_selected_mode']) and best==int(r['own_GT_best_mode']) and fixed==int(r['fixed_no_update_GT_best_mode'])
        assert abs(float(r['raw_selection_regret_m'])-(x['candidate_errors'][rawmode]-x['candidate_errors'].min()))<1e-9
        assert abs(float(r['post_selection_regret_m'])-(x['candidate_errors'][postmode]-x['candidate_errors'].min()))<1e-9
        margin=lambda z:float(z[fixed]-np.delete(z,fixed).max())
        assert abs(float(r['delta_fixed_GT_best_margin'])-(margin(x['raw_logits'])-margin(base['raw_logits'])))<1e-9
        assert np.allclose(x['post_logits']-x['raw_logits'],np.where(x['post_logits']<x['raw_logits']-900,-999.,0.),atol=1e-4)
    for trial in [0,1,2]:
        for arm in ['no_update','plan_only','evo_only','joint']:assert sum(r['trial']==trial and r['arm']==arm for r in raw)==9
    tensor=read('tensor_gradient_paths.csv')
    for trial in [0,1,2]:
        for name in ['planning.classification','planning_query','attention_weights_for_hard_topk']:
            rr=[r for r in tensor if int(r['trial'])==trial and r['loss']=='evo' and r['tensor']==name]
            assert len(rr)==1 and rr[0]['gradient_state']=='none'
        rr=[r for r in tensor if int(r['trial'])==trial and r['loss']=='evo' and r['tensor']=='shared_agent_ego_features'];assert len(rr)==1 and rr[0]['gradient_state']=='nonzero'
    directional=read('raw_margin_directional_derivatives.csv');parts=read('raw_margin_directional_by_module.csv');assert len(directional)==9
    for r in directional:
        rr=[x for x in parts if x['sample_token']==r['sample_token']]
        assert abs(sum(float(x['directional_margin_change']) for x in rr)-float(r['predicted_margin_change_along_Evo_step']))<1e-14
        assert float(r['motion_output_branch_contribution'])==0 and float(r['predicted_margin_change_along_Evo_step'])!=0
    manifest_sources=json.loads((OUT/'input_manifest.json').read_text())
    for path,m in manifest_sources.items():
        p=Path(path);assert p.stat().st_size==m['bytes'] and p.stat().st_mtime_ns==m['mtime_ns']
        if p.suffix!='.pth':assert digest(p)==m['sha256']
    for path,m in json.loads((OUT/'dependency_source_audit.json').read_text()).items():assert digest(Path(path))==m['sha256']
    stems=['parameter_dependency_graph','module_gradient_flow','gt_best_score_margin_changes','selection_regret_changes','raw_margin_directional_derivatives','shared_parameter_controls']
    for stem in stems:
        with Image.open(OUT/'figures'/(stem+'.png')) as image:image.verify()
        assert (OUT/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF')
    cases=read('representative_cases.csv');assert len(cases)==3
    for r in cases:
        base=OUT/'cases'/r['sample_token']
        with Image.open(base/'six_mode_scores.png') as image:image.verify()
        assert (base/'six_mode_scores.pdf').read_bytes().startswith(b'%PDF')
    assert (OUT/'summary.md').stat().st_size>10000
    result={'status':'passed','real_valid_training_pairs':3,'real_Evo_matches':8,'independent_validation_frames':9,'independent_validation_scenes':9,
            'complete_main_conditions':4,'paired_evaluations_per_main_condition':27,'supplemental_path_control_evaluations':18,
            'n_parameter_gradient_records':len(params),'n_candidate_score_records':len(read('six_mode_scores.csv')),
            'gradient_none_zero_frozen_distinguished':True,'pseudo_branch_no_grad_verified':True,
            'native_raw_post_scores_and_GT_metrics_recomputed':True,'raw_margin_directional_paths_verified':9,
            'n_main_figures_verified':len(stems),'n_real_case_figures_verified':len(cases),
            'recorded_original_sources_configs_checkpoint_stats_unchanged':True}
    (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
