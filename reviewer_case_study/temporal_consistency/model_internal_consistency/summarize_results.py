#!/usr/bin/env python
"""No-GT internal residuals, coverage, and native scalar returns (including zeros)."""
import csv,json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;METHODS=['zeroshot','planning_only','oel']
def read(name):return list(csv.DictReader(open(OUT/name)))
def yes(x):return x is True or str(x)=='True'
def write(name,rows):
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def stat(rows,key):
 if not rows:return '','',''
 values=np.array([float(r[key]) for r in rows]);scenes=sorted({r['scene_token'] for r in rows});si={s:j for j,s in enumerate(scenes)};ids=np.array([si[r['scene_token']] for r in rows]);counts=np.bincount(ids);sums=np.bincount(ids,weights=values);rng=np.random.RandomState(0);draws=rng.randint(len(scenes),size=(1000,len(scenes)));boot=sums[draws].sum(1)/counts[draws].sum(1);lo,hi=np.percentile(boot,[2.5,97.5]);return float(values.mean()),float(lo),float(hi)

def main():
 plan=json.loads((OUT/'protocol.json').read_text());frames={p:read(p+'_frame_metrics.csv') for p in ['continuous','native']};summary=[];paired=[];commonactive=[];native_returns=[]
 for m in METHODS:
  for worker in [0,1]:
   checks=json.loads((OUT/('native_checks_'+m+'_worker'+str(worker)+'.json')).read_text())
   for c in checks:native_returns.append({'method':m,'worker':worker,**c})
 write('native_batch_returns.csv',native_returns)
 for protocol,allrows in frames.items():
  assert len(allrows)==3*plan['eligible_frame_pairs'];by={m:{r['sample_token']:r for r in allrows if r['method']==m} for m in METHODS};assert all(len(by[m])==plan['eligible_frame_pairs'] for m in METHODS)
  common=set.intersection(*({t for t,r in by[m].items() if int(r['used_matches'])>0} for m in METHODS))
  for scope in ['all_eligible','common_active_frames']:
   for m in METHODS:
    rr=[r for t,r in by[m].items() if scope=='all_eligible' or t in common];valid=[r for r in rr if int(r['used_matches'])>0];ngate=sum(yes(r['entropy_gate']) for r in rr);used=sum(int(r['used_matches']) for r in rr);r={'protocol':protocol,'scope':scope,'method':m,'eligible_frame_pairs':len(rr),'frames_with_next_confident_queries':sum(int(r['next_confident_queries'])>0 for r in rr),'entropy_gate_frames':ngate,'active_frame_pairs':len(valid),'active_frame_pct':100*len(valid)/max(1,len(rr)),'active_scenes':len({r['scene_token'] for r in valid}),'used_query_pairs':used,'nominal_topk_queries':10*len(rr),'query_match_pct_all':100*used/max(1,10*len(rr)),'query_match_pct_gated':100*used/max(1,10*ngate),'unmatched_or_gated_out_queries':10*len(rr)-used}
    for key in ['L1_m','L2_m']:
     avg,lo,hi=stat(valid,key);r['mean_frame_'+key]=avg;r['mean_frame_'+key+'_ci_low']=lo;r['mean_frame_'+key+'_ci_high']=hi;r['mean_query_'+key]=sum(int(x['used_matches'])*float(x[key]) for x in valid)/used if used else ''
    untruncated=[x for x in rr if x['untruncated_nearest_L1_m']!='']
    r['untruncated_nearest_frame_L1_m']=float(np.mean([float(x['untruncated_nearest_L1_m']) for x in untruncated])) if untruncated else '';r['untruncated_nearest_frame_L2_m']=float(np.mean([float(x['untruncated_nearest_L2_m']) for x in untruncated])) if untruncated else ''
    calls=[c for c in native_returns if c['method']==m]
    r['native_call_count']=len(calls) if protocol=='native' else '';r['mean_native_batch_return_including_empty']=float(np.mean([c['native_loss'] for c in calls])) if protocol=='native' else '';r['zero_native_call_pct']=100*sum(c['successful_frame_calls']==0 for c in calls)/len(calls) if protocol=='native' else '';summary.append(r)
  for t in sorted(common):
   r={'protocol':protocol,'sample_token':t,'next_sample_token':by['oel'][t]['next_sample_token'],'scene_token':by['oel'][t]['scene_token']}
   for m in METHODS:r[m+'_L1_m']=float(by[m][t]['L1_m']);r[m+'_L2_m']=float(by[m][t]['L2_m']);r[m+'_used_matches']=int(by[m][t]['used_matches'])
   commonactive.append(r)
  for baseline in ['zeroshot','planning_only']:
   rr=[{'scene_token':by['oel'][t]['scene_token'],'gain':float(by[baseline][t]['L1_m'])-float(by['oel'][t]['L1_m'])} for t in common];mean,lo,hi=stat(rr,'gain');paired.append({'protocol':protocol,'baseline':baseline,'common_active_frame_pairs':len(rr),'OEL_L1_improvement_m':mean,'OEL_L1_improvement_ci_low':lo,'OEL_L1_improvement_ci_high':hi,'OEL_L1_win_pct':100*np.mean([r['gain']>0 for r in rr]) if rr else ''})
 write('summary_by_protocol.csv',summary);write('paired_common_active_frames.csv',paired);write('common_active_frame_metrics.csv',commonactive)
 (OUT/'statistics.json').write_text(json.dumps({'finished':True,'perception_prediction_GT_used':False,'n_eligible_adjacent_pairs':plan['eligible_frame_pairs'],'summary':summary,'paired_common_active':paired},indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
