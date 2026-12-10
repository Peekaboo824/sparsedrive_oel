#!/usr/bin/env python
"""GT-associated temporal consistency diagnostics, never a replay of Evo loss.
Shared GT identities across methods and frames prevent nearest-neighbor self-match
from looking artificially consistent. No project code/results are modified.
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
CASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CASE))
from analyze import ROOT,load,pose,match
OUT=Path(__file__).resolve().parent
METHODS=['zeroshot','planning_only','oel']
def savecsv(name,rows):
 if not rows:return
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def analyze():
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp'])
 by={i['token']:i for i in infos};maps={m:load(CASE/(m+'_compact_v3.pkl'))['samples'] for m in METHODS}
 plan={r['sample_token']:r for r in csv.DictReader(open(CASE/'planning_all_matched.csv')) if r['valid_ego_3s']=='True'}
 poses={i['token']:pose(i) for i in infos};pairs=[]
 for i,n in zip(infos,infos[1:]):
  if i['scene_token']!=n['scene_token']:continue
  dt=(n['timestamp']-i['timestamp'])/1e6
  if not .4<dt<.6 or i['token'] not in plan:continue
  if all(i['token'] in maps[m] and n['token'] in maps[m] for m in METHODS):pairs.append((i,n,dt))
 metrics=[];frames=[];stats={}
 for threshold in [.2,.05]:
  cache={};records=[]
  for p,(i,n,dt) in enumerate(pairs):
   t=i['token'];nt=n['token'];T=np.linalg.inv(poses[nt])@poses[t];matches={};current_ids={int(v):j for j,v in enumerate(i['instance_inds'])};next_ids={int(v):j for j,v in enumerate(n['instance_inds'])}
   for m in METHODS:
    for inf in [i,n]:
     key=(m,inf['token'])
     if key not in cache:cache[key]=match(inf,maps[m][inf['token']],threshold)[1]
    cm=cache[(m,t)];nm=cache[(m,nt)]
    matches[m]={iid:(gi,next_ids[iid],cm[gi][0],nm[next_ids[iid]][0]) for iid,gi in current_ids.items() if iid in next_ids and gi in cm and next_ids[iid] in nm and i['gt_agent_fut_masks'][gi,0] and i['gt_names'][gi] not in ['barrier','traffic_cone']}
   common=set.intersection(*(set(matches[m]) for m in METHODS));fr=[]
   for iid in sorted(common):
    gi,ng,_,_=matches['oel'][iid];ego=i['gt_ego_fut_trajs'].cumsum(0);gttraj=i['gt_agent_fut_trajs'][gi,:6].cumsum(0)+i['gt_boxes'][gi,:2];pathdist=float(np.linalg.norm(gttraj[:,None]-np.r_[np.zeros((1,2)),ego][None],axis=-1).min());sync=float(np.linalg.norm(gttraj-ego,axis=-1).min())
    r={'threshold':threshold,'sample_token':t,'next_sample_token':nt,'scene_token':i['scene_token'],'dt_s':dt,'instance_index':iid,'gt_index':gi,'next_gt_index':ng,'class':str(i['gt_names'][gi]),'relevant':sync<=15 or pathdist<=8,'min_gt_path_distance_m':pathdist,'current_gt_distance_m':float(np.linalg.norm(i['gt_boxes'][gi,:2])),'valid_future_points':int(i['gt_agent_fut_masks'][gi,:6].sum()),'behavior':'stationary' if np.linalg.norm(i['gt_ego_fut_trajs'],axis=1).sum()<.5 else 'creeping' if np.linalg.norm(i['gt_ego_fut_trajs'],axis=1).sum()<3 else 'moving'}
    r['next_gt_x'],r['next_gt_y']=map(float,n['gt_boxes'][ng,:2])
    for m in METHODS:
     gi,ng,pi,ni=matches[m][iid];a=maps[m][t];b=maps[m][nt];mode=int(a['trajs_score'][pi].argmax());xy=a['trajs_3d'][pi,mode,0];pred=(T@np.r_[xy,0,1])[:2];det=b['boxes_3d'][ni,:2];gt=n['gt_boxes'][ng,:2]
     r[m+'_prediction_x'],r[m+'_prediction_y']=map(float,pred);r[m+'_next_detection_x'],r[m+'_next_detection_y']=map(float,det)
     r[m+'_consistency_L2']=float(np.linalg.norm(pred-det));r[m+'_consistency_L1']=float(np.abs(pred-det).mean());r[m+'_prediction_to_GT']=float(np.linalg.norm(pred-gt));r[m+'_next_detection_to_GT']=float(np.linalg.norm(det-gt));r[m+'_current_detection_to_GT']=float(np.linalg.norm(a['boxes_3d'][pi,:2]-i['gt_boxes'][gi,:2]));r[m+'_current_score']=float(a['scores_3d'][pi]);r[m+'_next_score']=float(b['scores_3d'][ni]);r[m+'_mode']=mode;r[m+'_planning_L2']=float(plan[t]['L2_'+m])
    r['consistency_gain_over_third']=r['planning_only_consistency_L2']-r['oel_consistency_L2'];r['prediction_GT_gain_over_third']=r['planning_only_prediction_to_GT']-r['oel_prediction_to_GT'];r['planning_gain_over_third']=r['planning_only_planning_L2']-r['oel_planning_L2'];r['planning_gain_over_zero']=r['zeroshot_planning_L2']-r['oel_planning_L2']
    # Avoid presenting mutual agreement of two wrong estimates as improvement.
    r['joint_positive']=bool(r['relevant'] and r['consistency_gain_over_third']>=.2 and r['prediction_GT_gain_over_third']>=.2 and r['planning_gain_over_third']>=.3 and r['planning_gain_over_zero']>=.3 and r['oel_next_detection_to_GT']<=r['planning_only_next_detection_to_GT']+.2)
    metrics.append(r);records.append(r);fr.append(r)
   if fr:
    r={'threshold':threshold,'sample_token':t,'next_sample_token':nt,'scene_token':i['scene_token'],'common_gt_agents':len(fr),'behavior':fr[0]['behavior']}
    for m in METHODS:
     for k in ['consistency_L2','consistency_L1','prediction_to_GT','next_detection_to_GT']:r[m+'_'+k]=float(np.mean([x[m+'_'+k] for x in fr]))
     r[m+'_planning_L2']=fr[0][m+'_planning_L2']
    r['consistency_gain_over_third']=r['planning_only_consistency_L2']-r['oel_consistency_L2'];r['planning_gain_over_third']=r['planning_only_planning_L2']-r['oel_planning_L2'];frames.append(r)
   if p%600==0:print('threshold',threshold,'pairs',p,'common GT-agent pairs',len(records),flush=True)
  fs=[r for r in frames if r['threshold']==threshold]
  summary={'eligible_adjacent_frame_pairs':len(pairs),'frame_pairs_with_common_agents':len(fs),'common_GT_agent_pairs':len(records),'relevant_common_GT_agent_pairs':sum(r['relevant'] for r in records),'positive_agent_pairs':sum(r['joint_positive'] for r in records)}
  for m in METHODS:
   summary[m]={k:float(np.mean([r[m+'_'+k] for r in records])) if records else None for k in ['consistency_L2','consistency_L1','prediction_to_GT','next_detection_to_GT']}
  if len(fs)>2:
   rho,pval=spearmanr([r['consistency_gain_over_third'] for r in fs],[r['planning_gain_over_third'] for r in fs]);summary['exploratory_frame_spearman']={'rho':float(rho),'p_value_not_scene_independent':float(pval)}
  stats[str(threshold)]=summary
  print('RESULT',threshold,json.dumps(summary),flush=True)
 savecsv('agent_pair_metrics.csv',metrics);savecsv('frame_pair_metrics.csv',frames)
 selected=[];scenes=set()
 for th in [.2,.05]:
  candidates=sorted([r for r in metrics if r['threshold']==th and r['joint_positive']],key=lambda r:-(r['planning_gain_over_third']+r['consistency_gain_over_third']))
  for r in candidates:
   if r['scene_token'] not in scenes:
    selected.append(r);scenes.add(r['scene_token'])
   if len(selected)>=3:break
  if len(selected)>=3:break
 # Retain original highlighted lead vehicle if lower threshold permits association.
 original=[r for r in metrics if r['sample_token']=='028a3f3a237e469cb099f6d9c8e7f2f4' and r['instance_index']==6149]
 if original and all(r['sample_token']!=original[0]['sample_token'] for r in selected):selected.append(sorted(original,key=lambda r:-r['threshold'])[0])
 savecsv('display_cases.csv',selected)
 (OUT/'statistics.json').write_text(json.dumps(stats,indent=2));print('DISPLAY',[(r['sample_token'],r['instance_index'],r['threshold'],r['joint_positive']) for r in selected],flush=True)
if __name__=='__main__':analyze()
