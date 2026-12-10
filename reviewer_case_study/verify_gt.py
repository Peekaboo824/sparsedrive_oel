#!/usr/bin/env python
"""Verify selected converter GT against original human nuScenes annotation tables."""
import csv,json
import numpy as np
from analyze import ROOT,OUT,load,pose,write_csv

def iter_array(path):
 decoder=json.JSONDecoder();buf='';pos=0;eof=False
 with open(path) as f:
  while True:
   if pos>len(buf)-65536 and not eof:
    buf=buf[pos:]+f.read(1<<20);pos=0;eof=len(buf)==0
   while pos<len(buf) and buf[pos] in ' \t\n\r[,':pos+=1
   if pos<len(buf) and buf[pos]==']':return
   if pos>=len(buf):
    if eof:return
    continue
   try:obj,end=decoder.raw_decode(buf,pos)
   except json.JSONDecodeError:
    more=f.read(1<<20)
    if not more:raise
    buf=buf[pos:]+more;pos=0;continue
   yield obj;pos=end

def main():
 d=ROOT/'data/nuscenes/v1.0-trainval';infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={i['token']:i for i in infos}
 samples={s['token']:s for s in json.loads((d/'sample.json').read_text())};instances=json.loads((d/'instance.json').read_text())
 rows=list(csv.DictReader(open(OUT/'recommended_cases.csv')));wanted=set();seqs={}
 for r in rows:
  t=r['sample_token'];seq=[t]
  for k in range(6):
   n=samples[seq[-1]]['next']
   if not n:break
   seq.append(n)
  seqs[t]=seq;wanted.update(seq)
 annotations={s:{} for s in wanted}
 for a in iter_array(d/'sample_annotation.json'):
  if a['sample_token'] in wanted:annotations[a['sample_token']][a['instance_token']]=a
 metrics=[]
 for row in rows:
  token=row['sample_token'];info=by[token];seq=seqs[token];inv=np.linalg.inv(pose(info))
  for gi,ii in enumerate(info['instance_inds']):
   it=instances[ii]['token'];a=annotations[token].get(it)
   if a is None:raise ValueError('Missing manual current annotation')
   center=(inv@np.r_[a['translation'],1])[:2]
   ce=float(np.linalg.norm(center-info['gt_boxes'][gi,:2]));gt=info['gt_agent_fut_trajs'][gi,:6].cumsum(0)+info['gt_boxes'][gi,:2]
   errors=[]
   for step,ft in enumerate(seq[1:]):
    a=annotations[ft].get(it)
    if a and info['gt_agent_fut_masks'][gi,step]:
     xy=(inv@np.r_[a['translation'],1])[:2];errors.append(float(np.linalg.norm(xy-gt[step])))
   metrics.append({'sample_token':token,'gt_index':gi,'instance_index':ii,'instance_token':it,'manual_current_center_error_m':ce,'verified_future_points':len(errors),'manual_future_max_error_m':max(errors) if errors else '', 'is_key':str(gi)==row.get('key_gt_index')})
 write_csv('gt_manual_annotation_verification.csv',metrics)
 result={'samples':len(rows),'gt_agents_verified':len(metrics),'future_points_verified':sum(r['verified_future_points'] for r in metrics),'max_current_center_discrepancy_m':max(r['manual_current_center_error_m'] for r in metrics),'max_future_discrepancy_m':max(r['manual_future_max_error_m'] for r in metrics if r['verified_future_points']), 'source':'Original nuScenes sample_annotation.json (human annotations), not model predictions or pseudo labels'}
 (OUT/'gt_verification_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
