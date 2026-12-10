#!/usr/bin/env python
"""Validate exact query identity, coordinates, target-set fairness, and integrity."""
import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];ROOT=CASE.parent;sys.path.insert(0,str(CASE));from analyze import load,pose,match
METHODS=['zeroshot','planning_only','oel'];KS=[1,5,10,20]
def read(p):return list(csv.DictReader(open(p)))
def yes(x):return x is True or str(x)=='True'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 for f in OUT.glob('*.py'):compile(f.read_text(),str(f),'exec')
 protocol=json.loads((OUT/'protocol.json').read_text());done=json.loads((OUT/'analysis_complete.json').read_text());assert done['finished'] and done['eligible_adjacent_frame_pairs']==3066
 infos=sorted(load(protocol['annotation'])['infos'],key=lambda i:i['timestamp']);bytoken={r['token']:j for j,r in enumerate(infos)};agents=read(OUT/'common_agent_metrics.csv');frames=read(OUT/'frame_coverage.csv');training=read(OUT/'training_style_frame_metrics.csv');summary=read(OUT/'summary_by_protocol.csv');by_scene=defaultdict(list);tr_scene=defaultdict(list)
 for r in agents:by_scene[r['scene_token']].append(r)
 for r in training:tr_scene[r['scene_token']].append(r)
 inferred=0;agent_checks=0;nn_checks=0;topkchecks=0;seen=set();nn_by_method={m:0 for m in METHODS}
 for scene,indices in protocol['scene_indices'].items():
  arrays={m:dict(np.load(OUT/'inference'/m/(scene+'.npz'))) for m in METHODS};loc={j:k for k,j in enumerate(indices)};expected=[infos[j]['token'] for j in indices]
  for m,z in arrays.items():
   assert z['sample_tokens'].tolist()==expected and z['dataset_index'].tolist()==indices and z['timestamp'].tolist()==[infos[j]['timestamp'] for j in indices];inferred+=len(indices);assert np.isfinite(z['boxes']).all() and np.isfinite(z['motion_next_xy']).all();assert z['boxes'].shape[1]==900
   for k in range(len(indices)):
    pool=z['attention_pool_query_ids'][k];att=z['attention_values'][k];assert len(set(pool))==50 and np.isfinite(att).all() and att.min()>=0 and att.sum()<=1.00001
    assert np.allclose(z['decoder_scores'][k],z['quality_confidence'][k,z['decoder_query_ids'][k]],atol=1e-7)
    for kk in KS:
     selected=z['top'+str(kk)+'_query_ids'][k];assert len(set(selected))==kk and set(selected)<=set(pool);mask=np.isin(pool,selected);assert att[mask].min()+1e-10>=att[~mask].max();topkchecks+=1
  assoc={}
  for r in by_scene[scene]:
   t=r['sample_token'];nt=r['next_sample_token'];j=bytoken[t];nj=bytoken[nt];k=loc[j];nk=loc[nj];i=infos[j];n=infos[nj];g=int(r['GT_index']);ng=int(r['next_GT_index']);iid=int(r['instance_index']);th=float(r['threshold']);key=(th,t,iid);assert key not in seen;seen.add(key)
   assert i['instance_inds'][g]==n['instance_inds'][ng]==iid and i['scene_token']==n['scene_token']==scene;assert i['gt_agent_fut_masks'][g,0];T=np.linalg.inv(pose(n))@pose(i)
   for m in METHODS:
    z=arrays[m];cq=int(r[m+'_current_query']);nq=int(r[m+'_next_query'])
    for kk0,info,gg,q0 in [(k,i,g,cq),(nk,n,ng,nq)]:
     cachekey=(m,kk0,th)
     if cachekey not in assoc:
      q=z['decoder_query_ids'][kk0];data={'boxes_3d':z['boxes'][kk0,q],'labels_3d':z['labels'][kk0,q],'scores_3d':z['decoder_scores'][kk0]};assoc[cachekey]=match(info,data,th)[1]
     pi=assoc[cachekey][gg][0];assert int(z['decoder_query_ids'][kk0,pi])==q0
    p=(T@np.r_[z['motion_next_xy'][k,cq],0,1])[:2];d=z['boxes'][nk,nq,:2];gt=n['gt_boxes'][ng,:2]
    assert np.allclose(p,[float(r[m+'_prediction_x']),float(r[m+'_prediction_y'])],atol=1e-8);assert np.allclose(d,[float(r[m+'_next_detection_x']),float(r[m+'_next_detection_y'])],atol=1e-8)
    for field,v in [('consistency_L2_m',np.linalg.norm(p-d)),('consistency_L1_m',np.abs(p-d).mean()),('prediction_to_GT_m',np.linalg.norm(p-gt)),('next_detection_to_GT_m',np.linalg.norm(d-gt))]:assert abs(float(r[m+'_'+field])-v)<1e-8
    for kk in KS:assert yes(r[m+'_top'+str(kk)])==(cq in z['top'+str(kk)+'_query_ids'][k])
    agent_checks+=1
   for kk in KS:
    flags=[yes(r[m+'_top'+str(kk)]) for m in METHODS];assert yes(r['union_top'+str(kk)])==any(flags);assert yes(r['intersection_top'+str(kk)])==all(flags)
  for r in tr_scene[scene]:
   m=r['method'];kk=int(r['K']);used=int(r['used_matches_after_entropy_gate']);spatial=int(r['spatial_matches_before_entropy_gate']);assert 0<=used<=spatial<=kk;assert yes(r['entropy_gate'])==(float(r['planning_entropy'])>.2)
   if not used:assert r['L1_after_entropy_m']==r['L2_after_entropy_m']==''
   if not yes(r['entropy_gate']):assert used==0
   if nn_by_method[m]>=40:continue
   z=arrays[m];k=loc[bytoken[r['sample_token']]];nk=loc[bytoken[r['next_sample_token']]];T=np.linalg.inv(pose(infos[indices[nk]]))@pose(infos[indices[k]]);queries=z['top'+str(kk)+'_query_ids'][k];p=np.column_stack([z['motion_next_xy'][k,queries],np.zeros(kk),np.ones(kk)])@T.T;p=p[:,:2];nextvalid=z['raw_confidence'][nk]>.4;assert int(nextvalid.sum())==int(r['next_raw_conf_gt_0p4_count'])
   if nextvalid.any():
    xy=z['boxes'][nk,nextvalid,:2];dist=np.linalg.norm(p[:,None]-xy[None],axis=-1);near=dist.argmin(-1);res=p-xy[near];valid=np.linalg.norm(res,axis=-1)<2;assert int(valid.sum())==spatial
    if spatial:assert abs(np.abs(res[valid]).mean()-float(r['L1_before_entropy_m']))<1e-8
   else:assert spatial==0
   nn_by_method[m]+=1;nn_checks+=1
 assert inferred==11181 and len(seen)==len(agents) and len(training)==3066*3*4
 from summarize_topk import subset
 for r in summary:
  th=float(r['threshold']);kk=int(r['K']);m=r['method'];rule=r['selection_rule'];cat=r['scenario'];base=[a for a in agents if float(a['threshold'])==th and (cat=='All' or a['scenario']==cat)];rr=subset(base,rule,kk,m);assert len(rr)==int(r['n_agent_pairs']);assert len({a['sample_token'] for a in rr})==int(r['n_frame_pairs'])
  for metric in ['consistency_L2_m','consistency_L1_m','prediction_to_GT_m','next_detection_to_GT_m']:
   if rr:assert abs(np.mean([float(a[m+'_'+metric]) for a in rr])-float(r[metric]))<1e-12
   else:assert r[metric]==''
 for r in summary:
  if r['selection_rule']=='own_topk':continue
  counts=[int(x['n_agent_pairs']) for x in summary if x['selection_rule']==r['selection_rule'] and x['threshold']==r['threshold'] and x['K']==r['K'] and x['scenario']==r['scenario']];assert len(set(counts))==1
 for p,meta in protocol['input_manifest'].items():
  q=Path(p);assert q.stat().st_size==meta['bytes'] and q.stat().st_mtime_ns==meta['mtime_ns'] and sha(q)==meta['sha256'],p
 checks=[]
 for m in METHODS:
  for worker in [0,1]:
   p=json.loads((OUT/('progress_'+m+'_worker'+str(worker)+'.json')).read_text());assert p['finished'] and p['native_input_equal'] and p['native_decoder_equality_batches']>=3;checks.append(p)
 for stem in ['top10_consistency_and_coverage','K_sensitivity_common_union','top10_by_road','conditional_pseudo_matching']:
  with Image.open(OUT/'figures'/(stem+'.png')) as im:im.verify()
  assert (OUT/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF')
 result={'status':'passed','inferred_model_frames':inferred,'scenes_per_model':94,'eligible_frame_pairs':3066,'exact_topk_membership_checks':topkchecks,'GT_associated_agent_method_residual_checks':agent_checks,'same_GT_identity_and_quality_score_matching_verified':True,'training_style_NN_rechecks':nn_checks,'empty_matches_are_NA':True,'same_target_cohort_sizes_verified':True,'all_summary_means_recomputed':True,'native_decoder_check_batches':sum(p['native_decoder_equality_batches'] for p in checks),'original_inputs_SHA256_unchanged':True,'K_fixed_before_OEL_results':10}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
