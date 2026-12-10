#!/usr/bin/env python
"""Whole-set diagnostics, score sensitivity and verified behavior strata."""
import csv,json
import numpy as np
from analyze import ROOT,OUT,PATHS,load,match,write_csv

def main():
 infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={i['token']:i for i in infos};rows=[r for r in csv.DictReader(open(OUT/'planning_all_matched.csv')) if r['valid_ego_3s']=='True'];maps={m:load(OUT/(m+'_compact_v3.pkl'))['samples'] for m in PATHS};stats=json.loads((OUT/'statistics.json').read_text())
 strata=[]
 for r in rows:
  i=by[r['sample_token']];dist=float(np.linalg.norm(i['gt_ego_fut_trajs'],axis=1).sum());r['gt_ego_path_length_m']=dist;r['behavior']='stationary' if dist<.5 else 'creeping' if dist<3 else 'moving'
 write_csv('planning_with_behavior.csv',rows)
 for behavior in ['stationary','creeping','moving']:
  subset=[r for r in rows if r['behavior']==behavior];z={'behavior':behavior,'n':len(subset)}
  for m in maps:
   z['mean_L2_'+m]=float(np.mean([float(r['L2_'+m]) for r in subset]));z['failure_rate_'+m]=float(np.mean([float(r['L2_'+m])>=stats['thresholds']['zeroshot_min_q90'] for r in subset]))
  z['oel_better_fraction']=float(np.mean([float(r['L2_improvement'])>0 for r in subset]));strata.append(z)
 write_csv('behavior_stratification.csv',strata)
 detection=[]
 for m in maps:
  for th in [.05,.1,.2,.3]:
   totals={'method':m,'score_threshold':th,'samples':len(rows),'gt_count':0,'matches':0,'predictions':0,'empty_prediction_frames':0};ces=[]
   for row in rows:
    token=row['sample_token'];idx,mat,ps=match(by[token],maps[m][token],th);totals['gt_count']+=len(idx);totals['matches']+=len(mat);totals['predictions']+=len(ps);totals['empty_prediction_frames']+=not ps;ces.extend(v[1] for v in mat.values())
   totals['micro_recall']=totals['matches']/totals['gt_count'];totals['micro_precision']=totals['matches']/max(1,totals['predictions']);totals['conditional_mean_center_error_m']=float(np.mean(ces)) if ces else None;detection.append(totals)
   print(m,th,totals['micro_recall'],flush=True)
 write_csv('detection_whole_set.csv',detection)
 # Primary and exploratory threshold counts: record rather than hide threshold selection.
 grid=[]
 for qz in [.8,.85,.9,.95]:
  for qo in [.2,.25,.3]:
   for delta in [1.,2.,3.]:
    z=np.quantile([float(r['L2_zeroshot']) for r in rows],qz);o=np.quantile([float(r['L2_oel']) for r in rows],qo)
    n=sum(float(r['L2_zeroshot'])>=z and float(r['L2_oel'])<=o and float(r['L2_improvement'])>=delta and float(r['Relative_improvement'])>=.5 for r in rows)
    grid.append({'zeroshot_quantile':qz,'oel_quantile':qo,'min_delta_m':delta,'count':n})
 write_csv('planning_threshold_sensitivity.csv',grid)
if __name__=='__main__':main()
