#!/usr/bin/env python
"""Independent, read-only analysis of saved SparseDrive outputs; no project imports.
Uses audited AST extraction of original PlanningMetric.compute_L2. Identity is
recovered from pose-only historical ego anchors, never from result array indices.
"""
import ast, gc, gzip, hashlib, io, json, pickle, sys
from pathlib import Path
import numpy as np
import torch
from pyquaternion import Quaternion
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PATHS = {
 'zeroshot':ROOT/'work_dirs/zeroshot_singapore_stage2/eval_boston_20261031_102036_899202993/results.pkl',
 'planning_only':ROOT/'work_dirs/e2e_without_detection_and_prediction_gt/results.pkl',
 'oel':ROOT/'work_dirs/oel_tr2.0_boston_8_2/results.pkl'}
CLASSES = ['car','truck','construction_vehicle','bus','trailer','barrier','motorcycle','bicycle','pedestrian','traffic_cone']
class CPUUnpickler(pickle.Unpickler):
 def find_class(self,m,n):
  if m=='torch.storage' and n=='_load_from_bytes': return lambda b:torch.load(io.BytesIO(b),map_location='cpu')
  return super().find_class(m,n)
def load(p):
 with open(p,'rb') as f:
  magic=f.read(2);f.seek(0)
  if magic==bytes([31,139]):
   with gzip.GzipFile(fileobj=f,mode='rb') as stream:return CPUUnpickler(stream).load()
  return CPUUnpickler(f).load()
def arr(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def write_csv(name,rows):
 import csv
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def pose(info):
 def T(rot,t):
  a=np.eye(4);a[:3,:3]=Quaternion(rot).rotation_matrix;a[:3,3]=t;return a
 return T(info['ego2global_rotation'],info['ego2global_translation'])@T(info['lidar2ego_rotation'],info['lidar2ego_translation'])
def identity(infos):
 # Exactly the non-trainable ego anchor in instance_queue.py. No extrapolation:
 # get() calls anchor_projection without time_intervals, so velocity is irrelevant.
 ts=np.stack([pose(i) for i in infos]);inv=np.linalg.inv(ts)
 fps={};inds={}
 for k in [1,2,3]:
  candidates=[];indices=[]
  for i in range(k,len(infos)):
   hist=[]
   for h in range(k,0,-1):
    p=np.array([0,.5,-1.06],dtype=np.float32);v=np.array([0,1],dtype=np.float32)
    for step in range(i-h+1,i+1):
     t=(inv[step]@ts[step-1]).astype(np.float32);p=t[:3,:3]@p+t[:3,3];v=t[:2,:2]@v
    yaw=np.arctan2(v[1],v[0]);hist.extend([*p,np.sin(yaw),np.cos(yaw)])
   candidates.append(hist);indices.append(i)
  fps[k]=cKDTree(np.array(candidates));inds[k]=np.array(indices)
 return fps,inds

def extract(infos):
 trees,indices=identity(infos);audit=[];stats={}; all_maps={}
 for method,p in PATHS.items():
  cp=OUT/(method+'_compact_v3.pkl')
  gp=ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl'
  signature={'algorithm':'sequential_float32_pose_v3','result_bytes':p.stat().st_size,'result_mtime_ns':p.stat().st_mtime_ns,'gt_bytes':gp.stat().st_size,'gt_mtime_ns':gp.stat().st_mtime_ns}
  if cp.exists():
   z=load(cp)
   if z.get('input_signature')==signature:
    all_maps[method]=z['samples'];audit+=z['audit'];stats[method]=z['stats'];continue
  print('Loading results',method,flush=True);results=load(p);mapped={};rows=[];reasons={}
  for ri,x in enumerate(results):
   r=x['img_bbox'];q=arr(r['ego_anchor_queue'])[0];k=min(3,len(q)-1)
   row=dict(method=method,result_index=ri,history_steps=k)
   if k<1:
    row['status']='no_geometric_history';rows.append(row);continue
   past=q[-k-1:-1];feat=np.concatenate([past[:,:3],np.sin(past[:,6:7]),np.cos(past[:,6:7])],axis=1).flatten()
   ds,ix=trees[k].query(feat,k=2);gi=int(indices[k][ix[0]])
   row.update(nearest_distance=float(ds[0]),second_distance=float(ds[1]),gt_index=gi,sample_token=infos[gi]['token'])
   # sub-millimetre/milliradian fit, and a separated second nearest neighbour.
   good=ds[0]<1e-4 and ds[1]>max(20*ds[0],1e-5)
   row['status']='unique_pose_fingerprint' if good else 'ambiguous_or_bad_geometry'
   if good:
    token=infos[gi]['token']
    if token in mapped:raise RuntimeError('Duplicate unique token '+method+' '+token)
    mask=arr(r['scores_3d'])>=.05
    mapped[token]={key:arr(r[key])[mask].copy() for key in ['boxes_3d','scores_3d','labels_3d','trajs_3d','trajs_score','instance_ids']}
    mapped[token].update({key:arr(r[key]).copy() for key in ['final_planning','planning','planning_score']})
    mapped[token]['result_index']=ri
    mapped[token]['score_counts']={str(th):int((arr(r['scores_3d'])>=th).sum()) for th in [.05,.1,.2,.3]}
    mapped[token]['max_detection_score']=float(arr(r['scores_3d']).max())
   rows.append(row)
  stats[method]={'total':len(results),'unique_matched':len(mapped),'status_counts':{s:sum(x['status']==s for x in rows) for s in set(x['status'] for x in rows)},'geometry_max_error':max(x['nearest_distance'] for x in rows if x['status']=='unique_pose_fingerprint')}
  print(stats[method],flush=True)
  z={'samples':mapped,'audit':rows,'stats':stats[method],'input_signature':signature}
  with open(cp,'wb') as f:pickle.dump(z,f,protocol=4)
  all_maps[method]=mapped;audit+=rows;del results;gc.collect()
 write_csv('identity_audit.csv',audit)
 return all_maps,stats

def planning(maps,infos):
 source=ROOT/'projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py'
 cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='PlanningMetric')
 fun=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='compute_L2')
 ns={'torch':torch};exec(compile(ast.Module(body=[fun],type_ignores=[]),str(source),'exec'),ns)
 common=set.intersection(*(set(x) for x in maps.values()));rows=[]
 for i in infos:
  token=i['token']
  if token not in common:continue
  r={'sample_token':token,'scene_token':i['scene_token'],'timestamp':i['timestamp'],'map_location':i['map_location'],'valid_ego_3s':bool(np.all(i['gt_ego_fut_masks'])),'command':['right','left','straight'][np.argmax(i['gt_ego_fut_cmd'])]}
  gt=torch.tensor(i['gt_ego_fut_trajs']).cumsum(0).unsqueeze(0)
  for method,m in maps.items():
   pred=torch.tensor(m[token]['final_planning']).unsqueeze(0)
   e=ns['compute_L2'](None,pred,gt,torch.ones_like(gt)).numpy()[0]
   r['L2_'+method]=float(e.mean())
   for t in [1,2,3]:
    r['L2_'+method+'_'+str(t)+'s']=float(e[:2*t].mean())
    r['endpoint_'+method+'_'+str(t)+'s']=float(e[2*t-1])
   r['official_avg_'+method]=float(np.mean([e[:2].mean(),e[:4].mean(),e[:6].mean()]))
  r['L2_improvement']=r['L2_zeroshot']-r['L2_oel'];r['Relative_improvement']=r['L2_improvement']/max(r['L2_zeroshot'],1e-8)
  r['L2_planning_only_minus_oel']=r['L2_planning_only']-r['L2_oel'];rows.append(r)
 write_csv('planning_all_matched.csv',rows)
 valid=[r for r in rows if r['valid_ego_3s']]
 dist={}
 for m in maps:
  v=np.array([r['L2_'+m] for r in valid]);dist[m]={'n':len(v),'mean':float(v.mean()),'std':float(v.std()),'official_avg':float(np.mean([r['official_avg_'+m] for r in valid])),'quantiles':{str(q):float(np.quantile(v,q)) for q in [0,.1,.2,.3,.5,.7,.8,.9,.95,.99,1]}}
 # Fixed data-dependent percentile screen. Do not relax merely to reach 30-50.
 zth=dist['zeroshot']['quantiles']['0.9'];oth=dist['oel']['quantiles']['0.3']
 broad=[r for r in valid if r['L2_zeroshot']>=dist['zeroshot']['quantiles']['0.8'] and r['L2_oel']<=oth and r['L2_improvement']>=1 and r['Relative_improvement']>=.5]
 write_csv('planning_broad_screen.csv',sorted(broad,key=lambda r:-r['L2_improvement']))
 candidates=[r for r in valid if r['L2_zeroshot']>=zth and r['L2_oel']<=oth and r['L2_improvement']>=3 and r['Relative_improvement']>=.5]
 candidates.sort(key=lambda r:-r['L2_improvement'])
 for j,r in enumerate(candidates):r['planning_rank']=j+1
 write_csv('planning_candidates.csv',candidates)
 stats={'common_identity_samples':len(common),'valid_3s_samples':len(valid),'incomplete_3s_excluded':len(rows)-len(valid),'distribution':dist,'thresholds':{'zeroshot_min_q90':zth,'oel_max_q30':oth,'min_absolute_improvement_m':3.,'min_relative_improvement':.5},'broad_screen_count':len(broad),'planning_candidates':len(candidates)}
 print(json.dumps(stats,indent=2),flush=True)
 return candidates,stats

def gt_agents(info):
 # Same mask as saved eval_config(use_valid_flag=False); class range follows nuScenes.
 mask=info['num_lidar_pts']>0;idx=np.flatnonzero(mask)
 labels=np.array([CLASSES.index(str(n)) if n in CLASSES else -1 for n in info['gt_names']])
 boxes=info['gt_boxes'];radius=np.linalg.norm(boxes[:,:2],axis=1)
 ranges=np.array([40 if l in [6,7,8] else 30 if l in [5,9] else 50 for l in labels])
 idx=idx[(labels[idx]>=0)&(radius[idx]<ranges[idx])]
 return idx,labels

def match(info,r,score_threshold=.2):
 # nuScenes confidence-ordered, same-class, greedy, strict center distance<2m.
 # Exact class names (stricter than motion eval's vehicle->car remapping).
 idx,lab=gt_agents(info);taken=set();matched={};predidx=[]
 for pi in sorted(range(len(r['scores_3d'])),key=lambda k:(-r['scores_3d'][k],-k)):
  if r['scores_3d'][pi]<score_threshold:continue
  label=int(r['labels_3d'][pi]);radius=np.linalg.norm(r['boxes_3d'][pi,:2]);rng=40 if label in [6,7,8] else 30 if label in [5,9] else 50
  if radius>=rng:continue
  predidx.append(pi);avail=[j for j in idx if j not in taken and lab[j]==label]
  if not avail:continue
  d=np.linalg.norm(info['gt_boxes'][avail,:2]-r['boxes_3d'][pi,:2],axis=1);j=int(np.argmin(d))
  if d[j]<2:
   gi=int(avail[j]);taken.add(gi);matched[gi]=(pi,float(d[j]))
 return idx,matched,predidx

def agent_eval(candidates,maps,infos):
 bytoken={i['token']:i for i in infos};arows=[];ranking=[]
 for row in candidates:
  row=dict(row);token=row['sample_token'];info=bytoken[token];matches={};preds={};metric={}
  for method in maps:
   r=maps[method][token];idx,mat,ps=match(info,r);matches[method]=mat
   row['detection_gt_count']=len(idx);row['det_matches_'+method]=len(mat);row['det_pred_count_'+method]=len(ps);row['det_recall_'+method]=len(mat)/max(len(idx),1);row['det_unmatched_preds_'+method]=len(ps)-len(mat)
   row['det_center_error_'+method]=float(np.mean([v[1] for v in mat.values()])) if mat else float('nan')
   metric[method]={}
   for gi,(pi,ce) in mat.items():
    mask=info['gt_agent_fut_masks'][gi,:6].astype(bool)
    if not mask.all() or info['gt_names'][gi] in ['barrier','traffic_cone']:continue
    g=info['gt_agent_fut_trajs'][gi,:6].cumsum(0)+info['gt_boxes'][gi,:2]
    traj=r['trajs_3d'][pi,:,:6,:];mode=int(np.argmax(r['trajs_score'][pi]));e=np.linalg.norm(traj-g[None],axis=-1)
    # Also translation-aligned displacement error separates motion from detection.
    aligned=traj-r['boxes_3d'][pi,None,None,:2]+info['gt_boxes'][gi,None,None,:2]
    ae=np.linalg.norm(aligned-g[None],axis=-1)
    metric[method][gi]={'center':ce,'ADE':float(e[mode].mean()),'FDE':float(e[mode,-1]),'minADE':float(e.mean(1).min()),'minFDE':float(e[:,-1].min()),'aligned_ADE':float(ae[mode].mean()),'mode':mode}
  common=set.intersection(*(set(x) for x in metric.values()));pair=set(metric['zeroshot'])&set(metric['oel'])
  row['motion_common_three_count']=len(common);row['motion_common_zero_oel_count']=len(pair)
  common_det=set.intersection(*(set(x) for x in matches.values()));row['det_common_three_count']=len(common_det)
  for method in maps:
   row['det_center_common_'+method]=float(np.mean([matches[method][j][1] for j in common_det])) if common_det else float('nan')
   for met in ['ADE','FDE','minADE','minFDE','aligned_ADE']:
    row['common_'+met+'_'+method]=float(np.mean([metric[method][j][met] for j in common])) if common else float('nan')
   row['motion_valid_matched_'+method]=len(metric[method])
  ego=info['gt_ego_fut_trajs'].cumsum(0)
  keys=[]
  for gi in sorted(pair):
   gt=info['gt_agent_fut_trajs'][gi,:6].cumsum(0)+info['gt_boxes'][gi,:2]
   sync=float(np.linalg.norm(gt-ego,axis=1).min());path=float(np.linalg.norm(gt[:,None]-np.concatenate([np.zeros((1,2)),ego])[None],axis=-1).min())
   relevant=sync<=15 or path<=8
   a={'sample_token':token,'scene_token':row['scene_token'],'gt_index':gi,'instance_index':int(info['instance_inds'][gi]),'class':str(info['gt_names'][gi]),'distance_now':float(np.linalg.norm(info['gt_boxes'][gi,:2])),'gt_speed_3s':float(np.linalg.norm(gt[-1]-info['gt_boxes'][gi,:2])/3),'min_sync_distance':sync,'min_path_distance':path,'relevant':relevant,'common_three':gi in common,'valid_future_points':6}
   for method in maps:
    if gi in metric[method]:
     a.update({method+'_'+k:v for k,v in metric[method][gi].items()})
   a['ADE_improvement']=a['zeroshot_ADE']-a['oel_ADE'];a['FDE_improvement']=a['zeroshot_FDE']-a['oel_FDE'];a['aligned_ADE_improvement']=a['zeroshot_aligned_ADE']-a['oel_aligned_ADE'];a['center_improvement']=a['zeroshot_center']-a['oel_center']
   a['prediction_improved']=a['zeroshot_ADE']>=1 and a['ADE_improvement']>=.5 and a['ADE_improvement']/a['zeroshot_ADE']>=.3
   a['perception_improved']=a['center_improvement']>=.3
   a['motion_dynamics_improved']=bool(a['zeroshot_aligned_ADE']>=1 and a['aligned_ADE_improvement']>=.3)
   a['strong_joint']=bool(relevant and a['prediction_improved'] and a['perception_improved'] and a['motion_dynamics_improved'])
   a['beats_third']=bool(gi in common and a['planning_only_ADE']-a['oel_ADE']>=.3 and row['L2_planning_only_minus_oel']>=.3)
   arows.append(a)
   if relevant:keys.append(a)
  # missed GT agents recovered by OEL are recorded separately, never given fabricated ADE.
  recovered=[j for j in set(matches['oel'])-set(matches['zeroshot']) if np.linalg.norm(info['gt_boxes'][j,:2])<=30]
  row['nearby_gt_recovered_count']=len(recovered)
  row['improved_relevant_agents']=sum(a['prediction_improved'] for a in keys)
  row['strong_joint_agents']=sum(a['strong_joint'] for a in keys)
  eligible=[a for a in keys if a['prediction_improved']]
  row['secondary_pass']=bool(eligible or recovered)
  row['strong_joint_pass']=bool(row['strong_joint_agents']>0)
  if keys:
   key=max(keys,key=lambda a:(a['strong_joint'],a['prediction_improved'],a['beats_third'],a['ADE_improvement']))
   row['key_gt_index']=key['gt_index'];row['key_instance_index']=key['instance_index'];row['key_class']=key['class'];row['key_common_three']=key['common_three'];row['key_beats_third']=key['beats_third']
   for k,v in key.items():
    if k not in ['sample_token','scene_token']:row['key_'+k]=v
  row['ranking_score']=10*row['strong_joint_pass']+5*bool(row.get('key_beats_third',False))+2*row['secondary_pass']+row['L2_improvement']+max(0,min(5,row.get('key_ADE_improvement',0)))
  ranking.append(row)
 ranking.sort(key=lambda r:(-r['secondary_pass'],-r['strong_joint_pass'],-r.get('key_beats_third',False),-r['ranking_score']))
 scenes=set();selected=[]
 for r in ranking:
  if r['secondary_pass'] and r['scene_token'] not in scenes and len(selected)<10:
   scenes.add(r['scene_token']);selected.append(r['sample_token'])
 # Complete the requested scene-diverse gallery with explicitly labelled planning-only evidence.
 for r in sorted(ranking,key=lambda r:-r['L2_improvement']):
  if r['scene_token'] not in scenes and len(selected)<10:
   scenes.add(r['scene_token']);selected.append(r['sample_token'])
 for k,r in enumerate(ranking):
  r['case_rank']=k+1;r['recommended']=r['sample_token'] in selected
  r['evidence_tier']='planning_and_prediction' if r['secondary_pass'] else 'planning_only_evidence'
  r['gallery_order']=selected.index(r['sample_token'])+1 if r['recommended'] else ''
 write_csv('agent_metrics.csv',arows);write_csv('case_study_ranking.csv',ranking)
 write_csv('recommended_cases.csv',[r for r in ranking if r['recommended']])
 return ranking,arows,{'secondary_pass':sum(r['secondary_pass'] for r in ranking),'strong_joint_pass':sum(r['strong_joint_pass'] for r in ranking),'recommended':selected}

def main():
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp'])
 assert len({i['token'] for i in infos})==len(infos)
 assert all(i['map_location']=='boston-seaport' for i in infos)
 maps,identity_stats=extract(infos);candidates,stats=planning(maps,infos)
 ranking,agents,ss=agent_eval(candidates,maps,infos)
 stats.update(ss);stats['identity']=identity_stats
 (OUT/'statistics.json').write_text(json.dumps(stats,indent=2))
 print('DONE',json.dumps(ss),flush=True)
if __name__=='__main__':main()
