#!/usr/bin/env python
"""Experiment 2: same scenario labels, same GT-agent pairs for all methods.
Reuses independently verified per-agent errors; no rematching on model query IDs.
"""
import csv,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));from analyze import load
METHODS=['zeroshot','planning_only','oel'];CATEGORIES=['Straight','Curved','Intersection','Turning','Stopped','Low-motion']
def csvrows(p):return list(csv.DictReader(open(p)))
def savecsv(name,rows):
 if not rows:return
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def truth(x):return x is True or str(x)=='True'
def mean(xs):return float(np.mean(xs)) if len(xs) else None

def main():
 labels={r['sample_token']:r for r in csvrows(OUT/'scenario_labels.csv')};planning={r['sample_token']:r for r in csvrows(OUT/'per_frame_planning.csv')}
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp'])
 seen={m:set() for m in METHODS}
 for r in csvrows(CASE/'identity_audit.csv'):
  if r['status']=='unique_pose_fingerprint':seen[r['method']].add(r['sample_token'])
 common=set.intersection(*(seen.values()));eligible=set()
 for i,n in zip(infos,infos[1:]):
  if i['token'] in labels and i['scene_token']==n['scene_token'] and .4<(n['timestamp']-i['timestamp'])/1e6<.6 and i['token'] in common and n['token'] in common:eligible.add(i['token'])
 agents=[]
 for r in csvrows(CASE/'temporal_consistency/agent_pair_metrics.csv'):
  if r['sample_token'] not in labels:continue
  lab=labels[r['sample_token']];r.update(scenario=lab['scenario'],map_intersection_hit=lab['map_intersection_hit'],GT_path_length_3s_m=lab['GT_path_length_3s_m'],GT_max_heading_change_3s_deg=lab['GT_max_heading_change_3s_deg'])
  for m in METHODS:
   r[m+'_collision_3s_pct']=float(planning[r['sample_token']][m+'_collision_3s_pct']);r[m+'_any_collision_3s_pct']=float(planning[r['sample_token']][m+'_any_collision_3s_pct'])
   assert abs(float(r[m+'_planning_L2'])-float(planning[r['sample_token']][m+'_L2_3s']))<1e-5
   r[m+'_planning_L2_3s']=float(r[m+'_planning_L2']);r[m+'_planning_L2']=float(planning[r['sample_token']][m+'_Avg_L2_m']);r[m+'_planning_Avg_L2_m']=r[m+'_planning_L2'];r[m+'_planning_Avg_Collision_pct']=float(planning[r['sample_token']][m+'_Avg_Collision_pct'])
  r['planning_gain_over_zero']=r['zeroshot_planning_L2']-r['oel_planning_L2'];r['planning_gain_over_third']=r['planning_only_planning_L2']-r['oel_planning_L2'];r['planning_metric']='project_Avg_L2_m'
  r['consistency_gain_over_zero']=float(r['zeroshot_consistency_L2'])-float(r['oel_consistency_L2']);r['prediction_GT_gain_over_zero']=float(r['zeroshot_prediction_to_GT'])-float(r['oel_prediction_to_GT'])
  agents.append(r)
 savecsv('per_agent_consistency_with_scenario.csv',agents)
 frame=[]
 for r in csvrows(CASE/'temporal_consistency/frame_pair_metrics.csv'):
  if r['sample_token'] not in labels:continue
  r['scenario']=labels[r['sample_token']]['scenario']
  for m in METHODS:
   r[m+'_planning_L2_3s']=float(r[m+'_planning_L2']);r[m+'_planning_L2']=float(planning[r['sample_token']][m+'_Avg_L2_m']);r[m+'_planning_Avg_L2_m']=r[m+'_planning_L2'];r[m+'_planning_Avg_Collision_pct']=float(planning[r['sample_token']][m+'_Avg_Collision_pct'])
  r['planning_gain_over_zero']=r['zeroshot_planning_L2']-r['oel_planning_L2'];r['planning_gain_over_third']=r['planning_only_planning_L2']-r['oel_planning_L2'];r['planning_metric']='project_Avg_L2_m'
  frame.append(r)
 savecsv('per_frame_consistency_with_scenario.csv',frame)
 output=[]
 for grouping in ['primary','tag']:
  for cat in ['All']+CATEGORIES:
   ts={t for t,r in labels.items() if cat=='All' or (r['scenario']==cat if grouping=='primary' else truth(r['tag_'+cat]))}
   for threshold in [.2,.05]:
    aa=[r for r in agents if r['sample_token'] in ts and float(r['threshold'])==threshold];ff=[r for r in frame if r['sample_token'] in ts and float(r['threshold'])==threshold];ft={r['sample_token'] for r in ff};nn=len(ts & eligible)
    for m in METHODS:
     row={'grouping':grouping,'scenario':cat,'threshold':threshold,'method':m,'n_all_planning_frames':len(ts),'n_eligible_temporal_pairs':nn,'n_frame_pairs_with_common_agents':len(ft),'frame_pair_coverage_pct':100*len(ft)/nn if nn else None,'n_common_gt_agent_pairs':len(aa),'n_scenes_with_common_agents':len({r['scene_token'] for r in aa}),'n_relevant_agent_pairs':sum(truth(r['relevant']) for r in aa)}
     for key in ['consistency_L2','consistency_L1','prediction_to_GT','next_detection_to_GT']:row['agent_mean_'+key]=mean([float(r[m+'_'+key]) for r in aa])
     row['frame_mean_consistency_L2']=mean([float(r[m+'_consistency_L2']) for r in ff]);row['planning_L2_same_frames']=mean([float(planning[t][m+'_Avg_L2_m']) for t in ft]);row['collision_3s_pct_same_frames']=mean([float(planning[t][m+'_collision_3s_pct']) for t in ft]);row['planning_L2_all_scenario_frames']=mean([float(planning[t][m+'_Avg_L2_m']) for t in ts])
     row['planning_metric']='project_Avg_L2_m';row['planning_Avg_L2_same_frames_m']=row['planning_L2_same_frames'];row['planning_Avg_L2_all_scenario_frames_m']=row['planning_L2_all_scenario_frames'];row['planning_Avg_Collision_pct_same_frames']=mean([float(planning[t][m+'_Avg_Collision_pct']) for t in ft]);row['planning_Avg_Collision_pct_all_scenario_frames']=mean([float(planning[t][m+'_Avg_Collision_pct']) for t in ts])
     if len(ff)>2:
      x=[float(r['zeroshot_consistency_L2'])-float(r[m+'_consistency_L2']) for r in ff];y=[float(planning[r['sample_token']]['zeroshot_Avg_L2_m'])-float(planning[r['sample_token']][m+'_Avg_L2_m']) for r in ff]
      row['exploratory_spearman_consistency_gain_vs_planning_gain']=float(spearmanr(x,y)[0]) if np.std(x)>0 and np.std(y)>0 else None
     else:row['exploratory_spearman_consistency_gain_vs_planning_gain']=None
     output.append(row)
 savecsv('experiment2_consistency_by_scenario.csv',output)
 # Transparent selection for experiment 3. Lower-score diagnostics stay separate.
 candidates=[]
 for r in agents:
  z=float(r['zeroshot_planning_L2']);o=float(r['oel_planning_L2']);gain=z-o
  ok=truth(r['relevant']) and z>=2 and o<=1 and gain>=1 and gain/max(z,1e-9)>=.5 and float(r['oel_any_collision_3s_pct'])==0 and float(r['consistency_gain_over_zero'])>=.2 and float(r['prediction_GT_gain_over_zero'])>=.2
  if ok:
   r=dict(r);r.pop('joint_positive',None);r['passes_user_case_requirements']=True;r['moving_or_turning_case']=r['scenario'] not in ['Stopped','Low-motion'];r['also_consistency_better_than_third']=float(r['planning_only_consistency_L2'])-float(r['oel_consistency_L2'])>=.2;r['OEL_L2_below_0p5']=o<=.5;r['minimum_OEL_score']=min(float(r['oel_current_score']),float(r['oel_next_score']));r['L2_gain_over_zero']=gain;candidates.append(r)
 candidates.sort(key=lambda r:(-float(r['threshold']),-r['moving_or_turning_case'],-r['also_consistency_better_than_third'],float(r['min_gt_path_distance_m']),-r['OEL_L2_below_0p5'],-r['minimum_OEL_score'],-r['L2_gain_over_zero']))
 savecsv('experiment3_case_candidates.csv',candidates)
 selected=candidates[0] if candidates else None
 (OUT/'representative_case.json').write_text(json.dumps(selected,indent=2))
 summary={'scenario_labels_reused_exactly':True,'eligible_adjacent_frame_pairs':len(eligible),'primary_score_threshold':.2,'sensitivity_score_threshold':.05,'source_consistency_rows':str(CASE/'temporal_consistency/agent_pair_metrics.csv'),'same_GT_identity_both_frames_and_three_models':True,'primary_planning_metric':'project_Avg_L2_m','primary_collision_metric':'project_Avg_Collision_pct','case_thresholds':{'planning_metric':'project_Avg_L2_m','zeroshot_L2_min_m':2.,'oel_L2_max_m':1.,'absolute_L2_gain_min_m':1.,'relative_L2_gain_min':.5,'consistency_L2_gain_over_zero_min_m':.2,'prediction_GT_gain_over_zero_min_m':.2,'oel_any_collision_3s_required':False},'primary_case_count':sum(float(r['threshold'])==.2 for r in candidates),'sensitivity_case_count':sum(float(r['threshold'])==.05 for r in candidates),'selected_sample_token':selected['sample_token'] if selected else None,'selected_threshold':float(selected['threshold']) if selected else None}
 (OUT/'experiment2_statistics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
