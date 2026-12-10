#!/usr/bin/env python
"""Report every frozen K/threshold/target rule, never choose the best-looking rule."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;METHODS=['zeroshot','planning_only','oel'];CATS=['All','Straight','Curved','Intersection'];KS=[1,5,10,20]
def read(name):return list(csv.DictReader(open(OUT/name)))
def write(name,rows):
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def yes(v):return v is True or str(v)=='True'
def subset(rows,rule,k,m):
 if rule=='all_common':return rows
 if rule=='source_topk':key='zeroshot_top'+str(k)
 elif rule=='own_topk':key=m+'_top'+str(k)
 else:key=rule.replace('_topk','_top')+str(k)
 return [r for r in rows if yes(r[key])]

def stats(rows,values):
 if not rows:return ('','','')
 values=np.array(values,float);keys=sorted({r['scene_token'] for r in rows});mapping={s:j for j,s in enumerate(keys)};ids=np.array([mapping[r['scene_token']] for r in rows]);counts=np.bincount(ids,minlength=len(keys));sums=np.bincount(ids,weights=values,minlength=len(keys));rng=np.random.RandomState(0);draws=rng.randint(len(keys),size=(1000,len(keys)));means=sums[draws].sum(1)/counts[draws].sum(1);ci=np.percentile(means,[2.5,97.5]);return float(values.mean()),float(ci[0]),float(ci[1])

def main():
 done=json.loads((OUT/'analysis_complete.json').read_text());assert done['finished'];agents=read('common_agent_metrics.csv');frames=read('frame_coverage.csv');training=read('training_style_frame_metrics.csv');summary=[];frame_summary=[];paired=[];coverage=[]
 for th in [.2,.05]:
  base=[r for r in agents if float(r['threshold'])==th];ff=[r for r in frames if float(r['threshold'])==th]
  for rule in ['all_common','union_topk','source_topk','intersection_topk','own_topk']:
   for k in ([0] if rule=='all_common' else KS):
    for cat in CATS:
     bb=[r for r in base if cat=='All' or r['scenario']==cat];eligible=[r for r in ff if cat=='All' or r['scenario']==cat]
     for m in METHODS:
      rr=subset(bb,rule,k,m);r={'threshold':th,'K':k,'selection_rule':rule,'scenario':cat,'method':m,'same_GT_targets_across_methods':rule!='own_topk','n_agent_pairs':len(rr),'n_unique_GT_instances':len({(v['scene_token'],v['instance_index']) for v in rr}),'n_frame_pairs':len({v['sample_token'] for v in rr}),'n_scenes':len({v['scene_token'] for v in rr}),'eligible_frame_pairs':len(eligible),'frame_coverage_pct':100*len({v['sample_token'] for v in rr})/max(1,len(eligible))}
      for metric in ['consistency_L2_m','consistency_L1_m','prediction_to_GT_m','next_detection_to_GT_m']:
       mean,lo,hi=stats(rr,[float(x[m+'_'+metric]) for x in rr]);r[metric]=mean;r[metric+'_ci_low']=lo;r[metric+'_ci_high']=hi
      summary.append(r);byframe=defaultdict(list)
      for a in rr:byframe[a['sample_token']].append(a)
      fr=[]
      for token,gg in byframe.items():
       x={'sample_token':token,'scene_token':gg[0]['scene_token']}
       for metric in ['consistency_L2_m','consistency_L1_m','prediction_to_GT_m','next_detection_to_GT_m']:x[metric]=float(np.mean([float(a[m+'_'+metric]) for a in gg]))
       fr.append(x)
      sr={q:v for q,v in r.items() if q not in ['consistency_L2_m','consistency_L1_m','prediction_to_GT_m','next_detection_to_GT_m'] and '_ci_' not in q}
      for metric in ['consistency_L2_m','consistency_L1_m','prediction_to_GT_m','next_detection_to_GT_m']:
       mean,lo,hi=stats(fr,[a[metric] for a in fr]);sr[metric]=mean;sr[metric+'_ci_low']=lo;sr[metric+'_ci_high']=hi
      frame_summary.append(sr)
     if rule!='own_topk':
      rr=subset(bb,rule,k,'oel')
      for baseline in ['zeroshot','planning_only']:
       differences=[float(a[baseline+'_consistency_L2_m'])-float(a['oel_consistency_L2_m']) for a in rr];mean,lo,hi=stats(rr,differences)
       paired.append({'threshold':th,'K':k,'selection_rule':rule,'scenario':cat,'baseline':baseline,'n_agent_pairs':len(rr),'n_unique_GT_instances':len({(v['scene_token'],v['instance_index']) for v in rr}),'n_frame_pairs':len({a['sample_token'] for a in rr}),'OEL_mean_improvement_m':mean,'OEL_mean_improvement_ci_low':lo,'OEL_mean_improvement_ci_high':hi,'OEL_win_pct':float(np.mean(np.array(differences)>0)*100) if rr else '', 'tie_pct':float(np.mean(np.array(differences)==0)*100) if rr else ''})
  for cat in CATS:
   ss=[r for r in ff if cat=='All' or r['scenario']==cat]
   for m in METHODS:
    for k in KS:
     count=sum(int(r[m+'_top'+str(k)+'_valid_agent_pairs']) for r in ss);total=sum(int(r[m+'_valid_agent_pairs']) for r in ss);coverage.append({'threshold':th,'scenario':cat,'method':m,'K':k,'eligible_frame_pairs':len(ss),'nominal_selected_queries':len(ss)*k,'own_topk_with_both_frame_GT_matches':count,'own_topk_GT_pair_coverage_pct':100*count/max(1,len(ss)*k),'all_own_valid_GT_agent_pairs':total,'note':'Available within this method, before requiring common agents in other models.'})
 write('summary_by_protocol.csv',summary);write('frame_weighted_summary.csv',frame_summary);write('paired_comparisons.csv',paired);write('own_topk_availability.csv',coverage)
 conditional=[]
 for cat in CATS:
  for m in METHODS:
   for k in KS:
    rr=[r for r in training if r['method']==m and int(r['K'])==k and (cat=='All' or r['scenario']==cat)];gated=[r for r in rr if yes(r['entropy_gate'])];used=[r for r in rr if int(r['used_matches_after_entropy_gate'])>0];n=sum(int(r['used_matches_after_entropy_gate']) for r in rr);before=sum(int(r['spatial_matches_before_entropy_gate']) for r in rr)
    r={'method':m,'K':k,'scenario':cat,'eligible_frame_pairs':len(rr),'entropy_gate_frame_pairs':len(gated),'next_raw_conf_gt0p4_available_frames':sum(int(r['next_raw_conf_gt_0p4_count'])>0 for r in rr),'frames_with_used_matches':len(used),'used_agent_pairs':n,'nominal_selected_queries':k*len(rr),'gated_nominal_selected_queries':k*len(gated),'used_fraction_all_selected_pct':100*n/max(1,k*len(rr)),'used_fraction_gated_selected_pct':100*n/max(1,k*len(gated)),'mean_frame_L1_m':float(np.mean([float(r['L1_after_entropy_m']) for r in used])) if used else '', 'mean_frame_L2_m':float(np.mean([float(r['L2_after_entropy_m']) for r in used])) if used else '', 'mean_agent_L1_m':sum(int(x['used_matches_after_entropy_gate'])*float(x['L1_after_entropy_m']) for x in used)/n if n else '', 'mean_agent_L2_m':sum(int(x['used_matches_after_entropy_gate'])*float(x['L2_after_entropy_m']) for x in used)/n if n else '', 'spatial_matches_before_entropy_gate':before,'limit':'Continuous eval next frame; confidence- and distance-truncated; own targets differ; not exact Evo training replay or fair ranking.'};conditional.append(r)
 write('training_style_summary.csv',conditional)
 primary=[r for r in summary if r['selection_rule']=='union_topk' and r['K']==10 and r['scenario']=='All'];result={'primary_K':10,'primary_selection':'union_topk on common GT agents','primary_rows':primary,'fresh_inference_frames_per_method':3727,'eligible_adjacent_frame_pairs':3066,'all_protocol_rows':len(summary),'paired_comparison_rows':len(paired),'training_style_rows':len(conditional)}
 (OUT/'statistics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
