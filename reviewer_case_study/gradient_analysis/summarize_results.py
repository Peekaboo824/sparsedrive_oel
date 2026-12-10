#!/usr/bin/env python
"""Summarize real gradients, disjoint parameter groups and matched single steps."""
import csv,json,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import mmcv
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import OUT,ROOT,CASE,csvwrite,digest
from gradient_paths import parameter_group


def read(name):return list(csv.DictReader(open(OUT/name)))
def number(x):return float(x) if x not in ['',None] else None


def main():
    cfg=mmcv.Config.fromfile(str(OUT/'effective_runtime_config.py'))
    proxy=SimpleNamespace(head=SimpleNamespace(**{k:SimpleNamespace(operation_order=v.operation_order) for k,v in cfg.model.head.items() if k in ['det_head','map_head','motion_plan_head']}))
    params=read('parameter_gradients.csv');groups={}
    for r in params:
        r['group']=parameter_group(r['parameter'],proxy);key=(r['trial'],r['group'])
        if key not in groups:groups[key]={'trial':int(r['trial']),'group':r['group'],'total_parameter_tensors':0,'trainable_parameter_tensors':0,'frozen_parameter_tensors':0,'trainable_elements':0,'frozen_elements':0,'plan_none_tensors':0,'plan_zero_tensors':0,'plan_nonzero_tensors':0,'evo_none_tensors':0,'evo_zero_tensors':0,'evo_nonzero_tensors':0,'plan_nonzero_elements':0,'evo_nonzero_elements':0,'plan_norm2':0.,'evo_norm2':0.,'shared_tensors':0,'shared_nonzero_tensors':0,'shared_dot':0.,'shared_plan_norm2':0.,'shared_evo_norm2':0.}
        g=groups[key];trainable=r['trainable']=='True';num=int(r['numel']);g['total_parameter_tensors']+=1
        g['trainable_parameter_tensors' if trainable else 'frozen_parameter_tensors']+=1;g['trainable_elements' if trainable else 'frozen_elements']+=num
        pn=number(r['plan_grad_norm']);en=number(r['evo_grad_norm'])
        for loss,norm in [('plan',pn),('evo',en)]:
            if trainable:g[loss+'_'+r[loss+'_state']+'_tensors']+=1
            g[loss+'_nonzero_elements']+=int(r[loss+'_nonzero_elements']);g[loss+'_norm2']+=(norm or 0.)**2
        if r['both_losses_reach_parameter']=='True':
            g['shared_tensors']+=1;g['shared_nonzero_tensors']+=r['plan_state']=='nonzero' and r['evo_state']=='nonzero'
            g['shared_plan_norm2']+=(pn or 0.)**2;g['shared_evo_norm2']+=(en or 0.)**2
            cosine=number(r['gradient_cosine']);g['shared_dot']+=(cosine or 0.)*(pn or 0.)*(en or 0.)
    group_rows=list(groups.values())
    for g in group_rows:
        for loss in ['plan','evo']:
            g[loss+'_grad_norm']=math.sqrt(g[loss+'_norm2'])
            g[loss+'_nonzero_tensor_coverage_pct']=100*g[loss+'_nonzero_tensors']/g['trainable_parameter_tensors'] if g['trainable_parameter_tensors'] else None
            g[loss+'_nonzero_element_coverage_pct']=100*g[loss+'_nonzero_elements']/g['trainable_elements'] if g['trainable_elements'] else None
        g['shared_gradient_cosine']=g['shared_dot']/math.sqrt(g['shared_plan_norm2']*g['shared_evo_norm2']) if g['shared_plan_norm2'] and g['shared_evo_norm2'] else None
    csvwrite('parameter_gradients.csv',params);csvwrite('module_gradients.csv',group_rows)
    global_rows=[]
    for trial in [0,1,2]:
        rr=[r for r in group_rows if r['trial']==trial];a=sum(r['shared_plan_norm2'] for r in rr);b=sum(r['shared_evo_norm2'] for r in rr)
        global_rows.append({'trial':trial,'shared_parameter_tensors':sum(r['shared_tensors'] for r in rr),'shared_nonzero_parameter_tensors':sum(r['shared_nonzero_tensors'] for r in rr),'shared_gradient_cosine':sum(r['shared_dot'] for r in rr)/math.sqrt(a*b),'plan_total_grad_norm':math.sqrt(sum(r['plan_norm2'] for r in rr)),'evo_total_grad_norm':math.sqrt(sum(r['evo_norm2'] for r in rr))})
    csvwrite('global_gradient_alignment.csv',global_rows)
    for filename in ['parameter_updates.csv']:
        rows=read(filename)
        for r in rows:r['group']=parameter_group(r['parameter'],proxy)
        csvwrite(filename,rows)
    inventory=json.loads((OUT/'parameter_inventory.json').read_text())
    for r in inventory:r['group']=parameter_group(r['parameter'],proxy)
    (OUT/'parameter_inventory.json').write_text(json.dumps(inventory,indent=2))
    records=torch.load(OUT/'validation_outputs.pt',map_location='cpu');base={(r['trial'],r['sample_token']):r for r in records if r['arm']=='no_update'}
    metrics=[];modes=[]
    for r in records:
        z=base[(r['trial'],r['sample_token'])];k0=int(z['candidate_errors'].argmin());k=int(r['candidate_errors'].argmin());mask=np.arange(6)!=k0;currentmask=np.arange(6)!=k
        raw=int(r['raw_logits'].argmax());post=int(r['post_logits'].argmax());e=r['candidate_errors']
        def margin(v,index):return float(v[index]-v[np.arange(6)!=index].max())
        row={a:r[a] for a in ['trial','arm','sample_token','scene_token','scenario','max_detection_confidence','n_rescore_penalized_modes']}
        row.update(fixed_no_update_GT_best_mode=k0,own_GT_best_mode=k,raw_selected_mode=raw,post_selected_mode=post,
                   raw_fixed_GT_best_margin=margin(r['raw_logits'],k0),post_fixed_GT_best_margin=margin(r['post_logits'],k0),
                   raw_own_GT_best_margin=margin(r['raw_logits'],k),oracle_Avg_L2_m=float(e.min()),
                   raw_selected_Avg_L2_m=float(e[raw]),post_selected_Avg_L2_m=float(e[post]),
                   raw_selection_regret_m=float(e[raw]-e.min()),post_selection_regret_m=float(e[post]-e.min()),
                   raw_oracle_hit_pct=100.*(raw==k),post_oracle_hit_pct=100.*(post==k),
                   raw_logits_Linf_change=float(np.abs(r['raw_logits']-z['raw_logits']).max()),
                   candidate_xy_Linf_change_m=float(np.abs(r['planning']-z['planning']).max()),
                   delta_fixed_GT_best_margin=margin(r['raw_logits'],k0)-margin(z['raw_logits'],k0),
                   delta_raw_regret_m=float(e[raw]-e.min()-(z['candidate_errors'][z['raw_logits'].argmax()]-z['candidate_errors'].min())),
                   delta_post_regret_m=float(e[post]-e.min()-(z['candidate_errors'][z['post_logits'].argmax()]-z['candidate_errors'].min())),
                   raw_mode_changed_from_no_update=raw!=int(z['raw_logits'].argmax()),post_mode_changed_from_no_update=post!=int(z['post_logits'].argmax()),
                   GT_best_mode_changed_from_no_update=k!=k0)
        metrics.append(row)
        for mode in range(6):modes.append({**{a:r[a] for a in ['trial','arm','sample_token','scenario']},'mode':mode,'raw_logit':float(r['raw_logits'][mode]),'post_rescore_logit':float(r['post_logits'][mode]),'Avg_L2_m':float(e[mode]),'raw_selected':mode==raw,'post_selected':mode==post,'fixed_no_update_GT_best':mode==k0})
    csvwrite('validation_step_metrics.csv',metrics);csvwrite('six_mode_scores.csv',modes)
    noise=[]
    for token in {r['sample_token'] for r in records}:
        rr=[r for r in records if r['arm']=='no_update' and r['sample_token']==token];k0=int(rr[0]['candidate_errors'].argmin())
        logits=np.stack([r['raw_logits'] for r in rr]);traj=np.stack([r['planning'] for r in rr]);marginvalues=np.array([margin(r['raw_logits'],k0) for r in rr])
        noise.append({'sample_token':token,'n_no_update_repeats':len(rr),'raw_logits_noise_range':float(np.ptp(logits,axis=0).max()),'candidate_xy_noise_range_m':float(np.ptp(traj,axis=0).max()),'raw_fixed_margin_noise_range':float(np.ptp(marginvalues))})
    csvwrite('no_update_repeat_noise.csv',noise)
    summary=[]
    for arm in sorted({r['arm'] for r in metrics}):
        for cat in ['All','Straight','Curved','Intersection']:
            rr=[r for r in metrics if r['arm']==arm and (cat=='All' or r['scenario']==cat)]
            row={'arm':arm,'scenario':cat,'n_paired_evaluations':len(rr),'n_training_directions':len({r['trial'] for r in rr}),'n_unique_validation_frames':len({r['sample_token'] for r in rr})}
            for key in ['raw_fixed_GT_best_margin','raw_selected_Avg_L2_m','post_selected_Avg_L2_m','raw_selection_regret_m','post_selection_regret_m','delta_fixed_GT_best_margin','delta_raw_regret_m','delta_post_regret_m','raw_logits_Linf_change','candidate_xy_Linf_change_m']:
                row['mean_'+key]=float(np.mean([r[key] for r in rr]))
            for key in ['raw_mode_changed_from_no_update','post_mode_changed_from_no_update','GT_best_mode_changed_from_no_update']:row['n_'+key]=sum(r[key] for r in rr)
            row['n_margin_improved']=sum(r['delta_fixed_GT_best_margin']>1e-6 for r in rr);row['n_margin_worsened']=sum(r['delta_fixed_GT_best_margin']<-1e-6 for r in rr)
            summary.append(row)
    csvwrite('single_step_summary.csv',summary)
    pertrial=[]
    for trial in [0,1,2]:
        for arm in ['no_update','plan_only','evo_only','joint']:
            rr=[r for r in metrics if r['trial']==trial and r['arm']==arm]
            pertrial.append({'trial':trial,'arm':arm,'n_fixed_validation_frames':len(rr),**{key:float(np.mean([r[key] for r in rr])) for key in ['delta_fixed_GT_best_margin','delta_raw_regret_m','delta_post_regret_m','raw_logits_Linf_change']}})
    csvwrite('per_training_direction_summary.csv',pertrial)
    extra_sources=[ROOT/'projects/mmdet3d_plugin/models'/p for p in ['detection3d/detection3d_head.py','detection3d/detection3d_blocks.py','map/map_blocks.py','motion/target.py']]
    (OUT/'dependency_source_audit.json').write_text(json.dumps({str(p):{'sha256':digest(p),'bytes':p.stat().st_size} for p in extra_sources if p.is_file()},indent=2))
    print('SUMMARIZED',len(metrics),'evaluations',len(modes),'candidate records',flush=True)


if __name__=='__main__':main()
