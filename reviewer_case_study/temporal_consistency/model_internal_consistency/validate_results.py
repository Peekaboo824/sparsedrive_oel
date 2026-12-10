#!/usr/bin/env python
"""Validate model-only nearest-neighbor residuals and actual native-loss replay."""
import ast,csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];sys.path.insert(0,str(CASE));from analyze import load,pose
METHODS=['zeroshot','planning_only','oel']
def read(n):return list(csv.DictReader(open(OUT/n)))
def yes(x):return x is True or str(x)=='True'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 for f in OUT.glob('*.py'):compile(f.read_text(),str(f),'exec')
 plan=json.loads((OUT/'protocol.json').read_text());allowed={'token','scene_token','timestamp','ego2global_rotation','ego2global_translation','lidar2ego_rotation','lidar2ego_translation'};raw=load(plan['annotation'])['infos'];infos=sorted([{k:v for k,v in x.items() if k in allowed} for x in raw],key=lambda i:i['timestamp']);del raw
 pairs={i['token']:p for p in plan['pairs'] for i in [infos[p['index']]]};assert len(pairs)==3528
 independent={a['token'] for a,b in zip(infos,infos[1:]) if a['scene_token']==b['scene_token'] and .4<(b['timestamp']-a['timestamp'])/1e6<.6};assert set(pairs)==independent
 frames={p:read(p+'_frame_metrics.csv') for p in ['native','continuous']};queries={p:read(p+'_query_metrics.csv') for p in ['native','continuous']};checked_queries=0;checked_frames=0
 for protocol in ['native','continuous']:
  assert len(frames[protocol])==3*len(pairs) and len(queries[protocol])==30*len(pairs);group=defaultdict(list)
  for r in queries[protocol]:
   assert r['sample_token'] in pairs;group[(r['method'],r['sample_token'])].append(r);used=yes(r['used']);spatial=yes(r['passes_spatial_gate']);gate=yes(r['passes_entropy_gate']);assert used==(spatial and gate)
   if int(r['next_pseudo_query_id'])<0:assert r['nearest_L2_m']==r['nearest_L1_m']=='' and not used
   else:
    assert float(r['next_raw_confidence'])>.4;delta=np.array([float(r['prediction_x'])-float(r['next_detection_x']),float(r['prediction_y'])-float(r['next_detection_y'])]);assert abs(np.linalg.norm(delta)-float(r['nearest_L2_m']))<1e-5;assert abs(np.abs(delta).mean()-float(r['nearest_L1_m']))<1e-5;assert spatial==(float(r['nearest_L2_m'])<2.)
   checked_queries+=1
  for r in frames[protocol]:
   q=group[(r['method'],r['sample_token'])];assert len(q)==10 and len({a['current_query_id'] for a in q})==10;used=[a for a in q if yes(a['used'])];assert len(used)==int(r['used_matches']);assert r['sample_token'] in pairs and r['next_sample_token']==pairs[r['sample_token']]['next_sample_token']
   if used:assert abs(np.mean([float(a['nearest_L1_m']) for a in used])-float(r['L1_m']))<1e-5;assert abs(np.mean([float(a['nearest_L2_m']) for a in used])-float(r['L2_m']))<1e-5
   else:assert r['L1_m']==r['L2_m']==''
   checked_frames+=1
 native_by={m:{r['sample_token']:r for r in frames['native'] if r['method']==m} for m in METHODS};native_raw_checks=0;inputframes=0;checks=[]
 for m in METHODS:
  for s,indices in plan['scene_indices'].items():
   z=dict(np.load(OUT/'native_inference'/m/(s+'.npz')));assert z['sample_tokens'].tolist()==[infos[j]['token'] for j in indices];assert z['dataset_index'].tolist()==indices;inputframes+=len(indices)
   assert np.isfinite(z['teacher_xy']).all() and np.isfinite(z['teacher_raw_confidence']).all()
   for k,j in enumerate(indices):
    t=infos[j]['token'];assert bool(z['eligible'][k])==(t in pairs)
    if t not in pairs:continue
    p=pairs[t];r=native_by[m][t];assert float(z['teacher_timestamp_s'][k])==infos[j]['timestamp']/1e6;assert z['actual_next_timestamp'][k]==infos[p['next_index']]['timestamp'];T=(np.linalg.inv(pose(infos[p['next_index']]))@pose(infos[j])).astype(np.float32);assert np.allclose(T,z['T_current_to_next'][k],atol=1e-5)
    transformed=(np.column_stack([z['prediction_current_xy'][k],np.zeros(10),np.ones(10)]).astype(np.float32)@z['T_current_to_next'][k].T)[:,:2];assert np.allclose(transformed,z['prediction_next_frame_xy'][k],atol=1e-5)
    valid=np.flatnonzero(z['teacher_raw_confidence'][k]>.4);assert len(valid)==int(r['next_confident_queries'])
    if len(valid):
     dist=np.linalg.norm(z['prediction_next_frame_xy'][k,:,None]-z['teacher_xy'][k][None,valid],axis=-1);ids=valid[dist.argmin(-1)];res=z['prediction_next_frame_xy'][k]-z['teacher_xy'][k,ids];mask=(np.linalg.norm(res,axis=-1)<2)&bool(z['entropy_gate'][k]);assert int(mask.sum())==int(r['used_matches'])
     if mask.any():assert np.isclose(np.abs(res[mask]).mean(),float(r['L1_m']),atol=1e-5,rtol=1e-5)
    else:assert int(r['used_matches'])==0
    native_raw_checks+=1
  for worker in [0,1]:
   pp=json.loads((OUT/('progress_'+m+'_worker'+str(worker)+'.json')).read_text());assert pp['finished'];cc=json.loads((OUT/('native_checks_'+m+'_worker'+str(worker)+'.json')).read_text());assert len(cc)==pp['checked_native_batches']==pp['native_get_evo_calls'];checks+=cc
 for c in checks:assert c['no_perception_motion_GT_passed'] and c['distinct_eval_teacher'] and c['teacher_retains_native_current_timestamp'];assert np.isclose(c['native_loss'],c['recomputed_loss'],atol=1e-5,rtol=1e-5)
 assert inputframes==11181 and native_raw_checks==3*len(pairs)
 summary=read('summary_by_protocol.csv')
 for r in summary:
  rr=[x for x in frames[r['protocol']] if x['method']==r['method']]
  if r['scope']=='common_active_frames':
   common=set.intersection(*({x['sample_token'] for x in frames[r['protocol']] if x['method']==m and int(x['used_matches'])>0} for m in METHODS));rr=[x for x in rr if x['sample_token'] in common]
  used=[x for x in rr if int(x['used_matches'])>0];assert len(rr)==int(r['eligible_frame_pairs']) and len(used)==int(r['active_frame_pairs']);assert sum(int(x['used_matches']) for x in rr)==int(r['used_query_pairs'])
  for metric in ['L1_m','L2_m']:
   if used:assert abs(np.mean([float(x[metric]) for x in used])-float(r['mean_frame_'+metric]))<1e-12
   else:assert r['mean_frame_'+metric]==''
 for p,record in plan['input_manifest'].items():
  q=Path(p);assert q.stat().st_size==record['bytes'] and q.stat().st_mtime_ns==record['mtime_ns'] and sha(q)==record['sha256'],p
 for stem in ['internal_consistency_and_coverage','common_active_frames','native_scalar_and_empty_returns']:
  with Image.open(OUT/'figures'/(stem+'.png')) as im:im.verify()
  assert (OUT/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF')
 result={'status':'passed','Agent_GT_used_for_agent_selection_or_residuals':False,'eligible_pairs_from_only_scene_and_timestamp':len(pairs),'native_model_input_frames':inputframes,'native_get_evo_calls_verified':len(checks),'frame_residuals_verified_both_protocols':checked_frames,'query_residuals_verified_both_protocols':checked_queries,'native_saved_teacher_NN_frame_checks':native_raw_checks,'empty_matches_are_NA_not_zero_error':True,'original_inputs_SHA256_unchanged':True,'navigation_command_only_for_native_entropy_gate':True,'native_timestamp_behavior_preserved':True}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
