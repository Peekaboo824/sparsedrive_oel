#!/usr/bin/env python
"""Use B=1 source scenes when the calibration detects a mode disagreement.
The fallback criterion uses model modes, never the GT error or its direction.
Full batched results remain available for sensitivity analysis.
"""
import csv,json,os,sys,shutil
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
from evaluate_source import Config,build_dataset,torch,Collisions,PlanningMetric,write


def main():
 torch.set_num_threads(1);plan=json.loads((OUT/'evaluation_plan.json').read_text());v=json.loads((OUT/'source_metric_validation.json').read_text());assert v['finished']
 dest=OUT/'source_per_frame_planning.csv';backup=OUT/'batched_source_per_frame_planning.csv'
 if not backup.exists():shutil.copy2(dest,backup)
 rows=list(csv.DictReader(open(backup)));by={r['sample_token']:r for r in rows};assert len(rows)==13066
 manifest=json.loads((OUT/'calibration_scene_manifest.json').read_text());calibration=set(manifest['scene_tokens']);parity=[]
 # Reconstruct the final audit from saved tensors, including cached/resumed scenes.
 for scene in sorted(calibration):
  ref=dict(np.load(OUT/'batch1_smoke/scene_outputs'/(scene+'.npz')));batch=dict(np.load(OUT/'scene_outputs'/(scene+'.npz')))
  assert ref['sample_tokens'].tolist()==batch['sample_tokens'].tolist()
  for k,t in enumerate(ref['sample_tokens']):
   parity.append({'sample_token':str(t),'scene_token':scene,'step':k,'candidate_max_abs_m':float(np.abs(batch['planning'][k]-ref['planning'][k]).max()),'raw_logit_max_abs':float(np.abs(batch['raw_logits'][k]-ref['raw_logits'][k]).max()),'final_point_max_L2_m':float(np.linalg.norm(batch['final_planning'][k]-ref['final_planning'][k],axis=-1).max()),'selected_mode_equal':bool(batch['post_logits'][k].argmax()==ref['post_logits'][k].argmax())})
 for worker in [0,1]:
  worker_scenes=set(plan['worker_scenes'][worker]);(OUT/('batch_parity_worker'+str(worker)+'.json')).write_text(json.dumps([r for r in parity if r['scene_token'] in worker_scenes],indent=2))
 expected=sum(len(plan['scene_indices'][s]) for s in calibration);assert len(parity)==expected and len({r['sample_token'] for r in parity})==expected
 selected=sorted({r['scene_token'] for r in parity if not r['selected_mode_equal']});collision=Collisions();ds=build_dataset(Config.fromfile(str(OUT/'source_runtime_config.py')).data.test);checks=[]
 nframes=0;nvalid=0
 for scene in selected:
  z=dict(np.load(OUT/'batch1_smoke/scene_outputs'/(scene+'.npz')));assert z['sample_tokens'].tolist()==[ds.data_infos[j]['token'] for j in plan['scene_indices'][scene]];nframes+=len(z['sample_tokens'])
  for k,t in enumerate(z['sample_tokens']):
   if t not in by:continue
   nvalid+=1;r=by[t];j=int(z['indices'][k]);info=ds.data_infos[j];assert t==info['token'];gt=info['gt_ego_fut_trajs'].cumsum(0);futures=[np.asarray(b).copy() for b in ds.get_ann_info(j)['fut_boxes']];gtflags=collision.flags(gt,futures)
   for method,key in [('corrected','final_planning'),('legacy','legacy_final_planning')]:
    pred=z[key][k];errors=np.linalg.norm(pred-gt,axis=-1);flags=collision.flags(pred,futures)&~gtflags
    for sec in [1,2,3]:r[method+'_L2_'+str(sec)+'s_m']=float(errors[:2*sec].mean());r[method+'_collision_'+str(sec)+'s_pct']=float(flags[:2*sec].mean()*100)
    r[method+'_Avg_L2_m']=float(np.mean([errors[:s].mean() for s in [2,4,6]]));r[method+'_Avg_Collision_pct']=float(np.mean([flags[:s].mean() for s in [2,4,6]])*100);r[method+'_any_collision_pct']=float(flags.any()*100)
    for step,f in enumerate(flags):r[method+'_collision_step'+str(step)]=int(f)
    if method=='corrected' and len(checks)<20:
     native=PlanningMetric();native.update(torch.tensor(pred.copy()).unsqueeze(0),torch.tensor(gt.copy()).unsqueeze(0),torch.ones(1,6,2),[torch.tensor(b).unsqueeze(0) for b in futures]);value=native.compute();assert np.allclose(value['L2'].numpy(),errors,atol=1e-5) and np.array_equal(value['obj_box_col'].numpy().astype(bool),flags);checks.append({'sample_token':str(t),'native_equal':True})
   r['inference_batch_size']=1;r['single_scene_fallback']=True
 for r in rows:
  if 'inference_batch_size' not in r:
   worker=next(k for k,s in enumerate(plan['worker_scenes']) if r['scene_token'] in s);r['inference_batch_size']=[4,8][worker];r['single_scene_fallback']=False
 write(dest,rows)
 before=list(csv.DictReader(open(backup)));deltas=[]
 for cat in ['All','Straight','Curved','Intersection']:
  a=[r for r in before if cat=='All' or r['scenario']==cat];b=[r for r in rows if cat=='All' or r['scenario']==cat]
  rr={'scenario':cat,'n_frames':len(a)}
  for key in ['corrected_Avg_L2_m','corrected_Avg_Collision_pct']:
   rr[key+'_full_batch']=float(np.mean([float(r[key]) for r in a]));rr[key+'_with_fallback']=float(np.mean([float(r[key]) for r in b]));rr[key+'_change']=rr[key+'_with_fallback']-rr[key+'_full_batch']
  deltas.append(rr)
 write(OUT/'batch_fallback_sensitivity.csv',deltas)
 result={'criterion':'Any final selected-mode disagreement between native chronological B=1 and B=4/8 in the 37 calibration scenes; use whole-scene B=1, irrespective of GT error direction.','calibration_scene_tokens':sorted(calibration),'calibration_frames':len(parity),'n_scenes':len(selected),'n_frames':nframes,'n_evaluated_frames':nvalid,'fallback_scene_tokens':selected,'fallback_source_directory':str(OUT/'batch1_smoke/scene_outputs'),'native_checks':checks,'unfiltered_native_polygon_checks':collision.reference_checks,'original_full_batch_metrics':str(backup),'primary_metrics':str(dest)}
 (OUT/'single_scene_fallback_manifest.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
 v['single_scene_fallback']=result;v['native_update_checks']=list({r['sample_token']:r for r in v['native_update_checks']+checks}.values());v['unfiltered_native_polygon_checks']=max(v['unfiltered_native_polygon_checks'],json.loads((OUT/'metric_progress.json').read_text())['unfiltered_native_polygon_checks']+collision.reference_checks);(OUT/'source_metric_validation.json').write_text(json.dumps(v,indent=2))


if __name__=='__main__':main()
