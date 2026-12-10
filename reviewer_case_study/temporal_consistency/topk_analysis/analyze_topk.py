#!/usr/bin/env python
"""GT-controlled Attention Top-K consistency and explicitly conditional diagnostics."""
import argparse,csv,json,sys,time,os
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];ROOT=CASE.parent
sys.path.insert(0,str(CASE));from analyze import load,pose,match
METHODS=['zeroshot','planning_only','oel'];KS=[1,5,10,20]

def write(path,rows):
 if not rows:return
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def readdata(path):return list(csv.DictReader(open(path)))
def truth(x):return x is True or str(x)=='True'

def analyze_scene(scene,indices,infos,plan,eligible,roads):
 arrays={m:dict(np.load(OUT/'inference'/m/(scene+'.npz'))) for m in METHODS};expected=[infos[j]['token'] for j in indices]
 for m,z in arrays.items():assert z['sample_tokens'].tolist()==expected and z['dataset_index'].tolist()==indices
 decoded={};associations={}
 for m,z in arrays.items():
  for k,j in enumerate(indices):
   q=z['decoder_query_ids'][k];decoded[(m,k)]={'boxes_3d':z['boxes'][k,q],'labels_3d':z['labels'][k,q],'scores_3d':z['decoder_scores'][k]}
   for threshold in [.2,.05]:associations[(m,k,threshold)]=match(infos[j],decoded[(m,k)],threshold)[1]
 rows=[];framecounts=[];training=[]
 for k in range(len(indices)-1):
  j=indices[k];nj=indices[k+1];i=infos[j];n=infos[nj];t=i['token'];nt=n['token'];dt=(n['timestamp']-i['timestamp'])/1e6
  if not .4<dt<.6 or t not in eligible:continue
  assert nj==j+1 and t in roads;scenario=roads[t]['scenario'];T=np.linalg.inv(pose(n))@pose(i);ids={int(v):g for g,v in enumerate(i['instance_inds'])};nextids={int(v):g for g,v in enumerate(n['instance_inds'])}
  validids={iid for iid,g in ids.items() if iid in nextids and i['gt_agent_fut_masks'][g,0] and i['gt_names'][g] not in ['barrier','traffic_cone']}
  for threshold in [.2,.05]:
   mm={};sets={}
   for m in METHODS:
    z=arrays[m];a=associations[(m,k,threshold)];b=associations[(m,k+1,threshold)]
    mm[m]={iid:(ids[iid],nextids[iid],int(z['decoder_query_ids'][k,a[ids[iid]][0]]),int(z['decoder_query_ids'][k+1,b[nextids[iid]][0]])) for iid in validids if ids[iid] in a and nextids[iid] in b}
    sets[m]=set(mm[m])
   common=set.intersection(*(sets[m] for m in METHODS));frame={'threshold':threshold,'sample_token':t,'next_sample_token':nt,'scene_token':scene,'scenario':scenario,'dt_s':dt,'GT_persistent_with_first_future':len(validids),'common_valid_GT_agents':len(common)}
   for m in METHODS:
    z=arrays[m];frame[m+'_valid_agent_pairs']=len(sets[m]);frame[m+'_raw_next_max']=float(z['raw_confidence'][k+1].max());frame[m+'_quality_next_max']=float(z['quality_confidence'][k+1].max())
    for kk in KS:frame[m+'_top'+str(kk)+'_valid_agent_pairs']=sum(v[2] in z['top'+str(kk)+'_query_ids'][k] for v in mm[m].values())
   for iid in sorted(common):
    g=ids[iid];ng=nextids[iid];r={'threshold':threshold,'sample_token':t,'next_sample_token':nt,'scene_token':scene,'scenario':scenario,'instance_index':iid,'GT_index':g,'next_GT_index':ng,'class':str(i['gt_names'][g]),'dt_s':dt,'GT_next_x':float(n['gt_boxes'][ng,0]),'GT_next_y':float(n['gt_boxes'][ng,1])}
    for m in METHODS:
     z=arrays[m];_,_,cq,nq=mm[m][iid];p=(T@np.r_[z['motion_next_xy'][k,cq],0,1])[:2];d=z['boxes'][k+1,nq,:2];gt=n['gt_boxes'][ng,:2];r[m+'_current_query']=cq;r[m+'_next_query']=nq;r[m+'_current_score']=float(z['quality_confidence'][k,cq]);r[m+'_next_score']=float(z['quality_confidence'][k+1,nq]);r[m+'_current_raw_score']=float(z['raw_confidence'][k,cq]);r[m+'_next_raw_score']=float(z['raw_confidence'][k+1,nq]);r[m+'_motion_mode']=int(z['motion_modes'][k,cq]);r[m+'_planning_entropy']=float(z['planning_entropy'][k])
     for name,xy in [('prediction',p),('next_detection',d)]:r[m+'_'+name+'_x']=float(xy[0]);r[m+'_'+name+'_y']=float(xy[1])
     r[m+'_consistency_L2_m']=float(np.linalg.norm(p-d));r[m+'_consistency_L1_m']=float(np.abs(p-d).mean());r[m+'_prediction_to_GT_m']=float(np.linalg.norm(p-gt));r[m+'_next_detection_to_GT_m']=float(np.linalg.norm(d-gt))
     pool=z['attention_pool_query_ids'][k];loc=np.flatnonzero(pool==cq);r[m+'_attention_weight']=float(z['attention_values'][k,loc[0]]) if len(loc) else ''
     for kk in KS:r[m+'_top'+str(kk)]=bool(cq in z['top'+str(kk)+'_query_ids'][k])
    for kk in KS:
     flags=[r[m+'_top'+str(kk)] for m in METHODS];r['union_top'+str(kk)]=any(flags);r['intersection_top'+str(kk)]=all(flags)
    rows.append(r)
   framecounts.append(frame)
  # Separate conditional pseudo-matching diagnostic, not the primary GT protocol.
  for m in METHODS:
   z=arrays[m];nextvalid=np.flatnonzero(z['raw_confidence'][k+1]>.4);nextxy=z['boxes'][k+1,nextvalid,:2];entropy=float(z['planning_entropy'][k]);gate=entropy>.2
   for kk in KS:
    queries=z['top'+str(kk)+'_query_ids'][k];p=np.column_stack([z['motion_next_xy'][k,queries],np.zeros(kk),np.ones(kk)])@T.T;p=p[:,:2]
    if len(nextvalid):
     distance=np.linalg.norm(p[:,None]-nextxy[None],axis=-1);nearest=distance.argmin(-1);residual=p-nextxy[nearest];valid=np.linalg.norm(residual,axis=-1)<2
    else:residual=np.zeros((kk,2));valid=np.zeros(kk,bool)
    used=int(valid.sum()) if gate else 0
    training.append({'sample_token':t,'next_sample_token':nt,'scene_token':scene,'scenario':scenario,'method':m,'K':kk,'planning_entropy':entropy,'entropy_gate':gate,'selected_queries':kk,'next_raw_conf_gt_0p4_count':len(nextvalid),'spatial_matches_before_entropy_gate':int(valid.sum()),'used_matches_after_entropy_gate':used,'L2_before_entropy_m':float(np.linalg.norm(residual[valid],axis=-1).mean()) if valid.any() else '', 'L1_before_entropy_m':float(np.abs(residual[valid]).mean()) if valid.any() else '', 'L2_after_entropy_m':float(np.linalg.norm(residual[valid],axis=-1).mean()) if used else '', 'L1_after_entropy_m':float(np.abs(residual[valid]).mean()) if used else ''})
 return rows,framecounts,training


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args();plan=json.loads((OUT/'protocol.json').read_text());infos=sorted(load(plan['annotation'])['infos'],key=lambda i:i['timestamp']);eligible={r['sample_token'] for r in readdata(CASE/'planning_all_matched.csv') if r['valid_ego_3s']=='True'};roads={r['sample_token']:r for r in readdata(CASE/'scenario_experiments/scenario_labels.csv')};assert len(eligible)==3159
 dest=OUT/'scene_metrics';dest.mkdir(exist_ok=True);done=set();rows=[];frames=[];training=[];start=time.time()
 for s in plan['scene_indices']:
  marker=dest/(s+'.json')
  if marker.exists():
   rows+=readdata(dest/(s+'_agents.csv'));frames+=readdata(dest/(s+'_frames.csv'));training+=readdata(dest/(s+'_training.csv'));done.add(s)
 while len(done)<plan['n_scenes']:
  available=[s for s in plan['scene_indices'] if s not in done and all((OUT/'inference'/m/(s+'.npz')).exists() for m in METHODS)]
  for s in available:
   rr,ff,tt=analyze_scene(s,plan['scene_indices'][s],infos,plan,eligible,roads)
   # Empty Agent files still have a readable header for resumability.
   for name,data in [('agents',rr),('frames',ff),('training',tt)]:
    path=dest/(s+'_'+name+'.csv')
    if data:write(path,data)
    else:path.write_text('sample_token\n')
   (dest/(s+'.json')).write_text(json.dumps({'scene_token':s,'agent_rows':len(rr),'threshold_frame_rows':len(ff),'training_rows':len(tt)}));rows+=rr;frames+=ff;training+=tt;done.add(s)
   progress={'processed_scenes':len(done),'total_scenes':plan['n_scenes'],'agent_rows_two_thresholds':len(rows),'eligible_frame_pairs':len(frames)//2,'elapsed_s':time.time()-start};(OUT/'analysis_progress.json').write_text(json.dumps(progress,indent=2))
   if len(done)%10==0:print(json.dumps(progress),flush=True)
  if len(done)==plan['n_scenes']:break
  if not args.watch:raise RuntimeError('Inference incomplete; use --watch.')
  time.sleep(5)
 assert len(frames)==6132 and len({(r['threshold'],r['sample_token']) for r in frames})==6132
 write(OUT/'common_agent_metrics.csv',rows);write(OUT/'frame_coverage.csv',frames);write(OUT/'training_style_frame_metrics.csv',training)
 (OUT/'analysis_complete.json').write_text(json.dumps({'finished':True,'scenes':len(done),'eligible_adjacent_frame_pairs':len(frames)//2,'common_agent_rows_two_thresholds':len(rows),'training_style_frame_K_method_rows':len(training)},indent=2));print('TOP-K ANALYSIS COMPLETE',flush=True)
if __name__=='__main__':main()
