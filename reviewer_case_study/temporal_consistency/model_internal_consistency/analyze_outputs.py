#!/usr/bin/env python
"""Residuals from model outputs only; no Agent GT or GT association reads."""
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];TOPK=OUT.parent/'topk_analysis';sys.path.insert(0,str(CASE));from analyze import load,pose
METHODS=['zeroshot','planning_only','oel'];POSE_KEYS={'token','scene_token','timestamp','ego2global_rotation','ego2global_translation','lidar2ego_rotation','lidar2ego_translation'}

def write(path,rows):
 with open(path,'w') as f:
  if not rows:f.write('sample_token\n');return
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def yes(x):return x is True or str(x)=='True'
def frame_row(protocol,method,info,nextinfo,entropy,confidence,projected,nextxy,selected,gate,native_l1=None,native_l2=None):
 target_ids=np.flatnonzero(confidence>.4);K=len(projected);nearest=np.full(K,-1,dtype=int);distance=np.full(K,np.nan);res=np.full((K,2),np.nan)
 if len(target_ids):
  distances=np.linalg.norm(projected[:,None]-nextxy[None,target_ids],axis=-1);ix=distances.argmin(-1);nearest=target_ids[ix];res=projected-nextxy[nearest];distance=np.linalg.norm(res,axis=-1)
 spatial=distance<2;used=spatial&gate;n=int(used.sum());r={'protocol':protocol,'method':method,'sample_token':info['token'],'next_sample_token':nextinfo['token'],'scene_token':info['scene_token'],'dt_s':(nextinfo['timestamp']-info['timestamp'])/1e6,'K':K,'planning_entropy':float(entropy),'entropy_gate':bool(gate),'next_confident_queries':len(target_ids),'spatial_matches':int(spatial.sum()),'used_matches':n,'match_fraction_pct':100*n/K,'L1_m':float(np.abs(res[used]).mean()) if n else '', 'L2_m':float(np.linalg.norm(res[used],axis=-1).mean()) if n else '', 'untruncated_nearest_L1_m':float(np.abs(res).mean()) if len(target_ids) else '', 'untruncated_nearest_L2_m':float(np.linalg.norm(res,axis=-1).mean()) if len(target_ids) else ''}
 if native_l1 is not None:
  if n:assert np.isclose(r['L1_m'],float(native_l1),atol=1e-5,rtol=1e-5) and np.isclose(r['L2_m'],float(native_l2),atol=1e-5,rtol=1e-5);r['L1_m']=float(native_l1);r['L2_m']=float(native_l2)
  else:assert np.isnan(float(native_l1)) and np.isnan(float(native_l2))
 agents=[]
 for rank in range(K):
  target=nextxy[nearest[rank]] if nearest[rank]>=0 else [np.nan,np.nan];agents.append({'protocol':protocol,'method':method,'sample_token':info['token'],'next_sample_token':nextinfo['token'],'scene_token':info['scene_token'],'attention_rank':rank+1,'current_query_id':int(selected[rank]),'next_pseudo_query_id':int(nearest[rank]),'next_raw_confidence':float(confidence[nearest[rank]]) if nearest[rank]>=0 else '', 'prediction_x':float(projected[rank,0]),'prediction_y':float(projected[rank,1]),'next_detection_x':float(target[0]) if nearest[rank]>=0 else '', 'next_detection_y':float(target[1]) if nearest[rank]>=0 else '', 'nearest_L2_m':float(distance[rank]) if nearest[rank]>=0 else '', 'nearest_L1_m':float(np.abs(res[rank]).mean()) if nearest[rank]>=0 else '', 'passes_spatial_gate':bool(spatial[rank]),'passes_entropy_gate':bool(gate),'used':bool(used[rank])})
 return r,agents

def continuous(plan,infos):
 rows=[];agents=[];pairs={p['index']:p for p in plan['pairs']}
 for m in METHODS:
  for scene,indices in plan['scene_indices'].items():
   z=dict(np.load(TOPK/'inference'/m/(scene+'.npz')));assert z['sample_tokens'].tolist()==[infos[j]['token'] for j in indices]
   for k,j in enumerate(indices[:-1]):
    if j not in pairs:continue
    nj=pairs[j]['next_index'];nk=k+1;assert indices[nk]==nj;info=infos[j];n=infos[nj];T=(np.linalg.inv(pose(n))@pose(info)).astype(np.float32);q=z['top10_query_ids'][k];hom=np.column_stack([z['motion_next_xy'][k,q],np.zeros(10),np.ones(10)]).astype(np.float32);projected=(hom@T.T)[:,:2]
    r,aa=frame_row('continuous',m,info,n,z['planning_entropy'][k],z['raw_confidence'][nk],projected,z['boxes'][nk,:,:2],q,bool(z['planning_entropy'][k]>.2));rows.append(r);agents+=aa
 assert len(rows)==3*plan['eligible_frame_pairs'];write(OUT/'continuous_frame_metrics.csv',rows);write(OUT/'continuous_query_metrics.csv',agents);(OUT/'continuous_complete.json').write_text(json.dumps({'finished':True,'frame_rows':len(rows),'query_rows':len(agents),'eligible_frame_pairs':plan['eligible_frame_pairs'],'GT_agent_fields_accessed':False},indent=2));print('CONTINUOUS NO-GT COMPLETE',len(rows),flush=True)

def native(plan,infos,watch):
 rows=[];agents=[];dest=OUT/'native_scene_metrics';dest.mkdir(exist_ok=True);done=set();jobs=[(m,s) for m in METHODS for s in plan['scene_indices']];pairs={p['index']:p for p in plan['pairs']}
 for m,s in jobs:
  prefix=m+'_'+s
  if (dest/(prefix+'.json')).exists():rows+=list(csv.DictReader(open(dest/(prefix+'_frames.csv'))));agents+=list(csv.DictReader(open(dest/(prefix+'_queries.csv'))));done.add((m,s))
 while len(done)<len(jobs):
  available=[(m,s) for m,s in jobs if (m,s) not in done and (OUT/'native_inference'/m/(s+'.npz')).exists()]
  for m,s in available:
   z=dict(np.load(OUT/'native_inference'/m/(s+'.npz')));rr=[];aa=[];indices=plan['scene_indices'][s];assert z['sample_tokens'].tolist()==[infos[j]['token'] for j in indices]
   for k,j in enumerate(indices):
    assert bool(z['eligible'][k])==(j in pairs)
    if j not in pairs:continue
    n=infos[pairs[j]['next_index']];assert float(z['teacher_timestamp_s'][k])==infos[j]['timestamp']/1e6;assert int(z['actual_next_timestamp'][k])==n['timestamp']
    r,a=frame_row('native_evo_eval',m,infos[j],n,z['planning_entropy'][k],z['teacher_raw_confidence'][k],z['prediction_next_frame_xy'][k],z['teacher_xy'][k],z['top10_query_ids'][k],bool(z['entropy_gate'][k]),z['frame_L1_m'][k],z['frame_L2_m'][k]);assert r['used_matches']==int(z['n_used'][k]);r['native_batch_loss']=float(z['native_batch_loss'][k]);r['teacher_timestamp_s']=float(z['teacher_timestamp_s'][k]);r['actual_next_timestamp_s']=n['timestamp']/1e6;rr.append(r);aa+=a
   prefix=m+'_'+s;write(dest/(prefix+'_frames.csv'),rr);write(dest/(prefix+'_queries.csv'),aa);(dest/(prefix+'.json')).write_text(json.dumps({'frame_rows':len(rr),'query_rows':len(aa)}));rows+=rr;agents+=aa;done.add((m,s))
   progress={'processed_model_scenes':len(done),'total_model_scenes':len(jobs),'native_eligible_frame_rows':len(rows),'native_query_rows':len(agents)};(OUT/'analysis_progress.json').write_text(json.dumps(progress,indent=2))
   if len(done)%20==0:print(json.dumps(progress),flush=True)
  if len(done)==len(jobs):break
  if not watch:raise RuntimeError('Native replay incomplete; use --watch.')
  time.sleep(5)
 assert len(rows)==3*plan['eligible_frame_pairs'];assert len(agents)==10*len(rows);write(OUT/'native_frame_metrics.csv',rows);write(OUT/'native_query_metrics.csv',agents);(OUT/'native_complete.json').write_text(json.dumps({'finished':True,'frame_rows':len(rows),'query_rows':len(agents),'eligible_frame_pairs':plan['eligible_frame_pairs'],'GT_agent_fields_accessed':False},indent=2));print('NATIVE NO-GT ANALYSIS COMPLETE',flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--continuous-only',action='store_true');args=p.parse_args();plan=json.loads((OUT/'protocol.json').read_text());raw=load(plan['annotation'])['infos'];infos=sorted([{k:v for k,v in r.items() if k in POSE_KEYS} for r in raw],key=lambda i:i['timestamp']);del raw
 if not (OUT/'continuous_complete.json').exists():continuous(plan,infos)
 if not args.continuous_only:native(plan,infos,args.watch)
if __name__=='__main__':main()
