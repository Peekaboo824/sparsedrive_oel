#!/usr/bin/env python
"""Experiment 1: GT/map-defined scenarios and original SparseDrive metrics.
Only independent artifacts are written. Original dataset and metric methods are
used unchanged; conservative circle filtering accelerates exact polygon checks.
"""
import csv,gc,hashlib,json,os,pickle,sys
from pathlib import Path
import numpy as np
import torch
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
torch.set_num_threads(1)
from analyze import load,pose,PATHS
from pyquaternion import Quaternion
from shapely.geometry import Point,LineString
from shapely.ops import unary_union
from shapely.prepared import prep
from nuscenes.map_expansion.map_api import NuScenesMap
from mmcv import Config
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric
from road_geometry import RoadGeometry,CATEGORIES
METHODS=list(PATHS)
TIMES=['0p5','1p0','1p5','2p0','2p5','3p0']
def savecsv(name,rows):
 if not rows:return
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def planning_cache():
 signature={m:[str(p),p.stat().st_size,p.stat().st_mtime_ns] for m,p in PATHS.items()}
 cache=OUT/'aligned_plans.pkl'
 if cache.exists():
  saved=load(cache)
  if saved['signature']==signature:return saved['plans']
 result={}
 for m,path in PATHS.items():
  x=load(CASE/(m+'_compact_v3.pkl'));sig=x['input_signature'];assert sig['result_bytes']==path.stat().st_size and sig['result_mtime_ns']==path.stat().st_mtime_ns,'Original result changed: '+m
  result[m]={t:r['final_planning'].copy() for t,r in x['samples'].items()};del x;gc.collect()
 with open(cache,'wb') as f:pickle.dump({'signature':signature,'plans':result},f,protocol=4)
 return result

def classify(infos,tokens):
 geometry=RoadGeometry(ROOT);labels=[]
 legacy_path=OUT/'legacy_mixed_classification/scenario_labels.csv'
 legacy={r['sample_token']:r['scenario'] for r in csv.DictReader(open(legacy_path))} if legacy_path.exists() else {}
 for j,i in enumerate(infos):
  if i['token'] not in tokens or not np.all(i['gt_ego_fut_masks']):continue
  future=infos[j:j+7];assert len(future)==7 and all(x['scene_token']==i['scene_token'] for x in future)
  dt=np.diff([x['timestamp'] for x in future])/1e6;assert np.all(dt>0)
  xy=np.array([x['ego2global_translation'][:2] for x in future]);road=geometry.classify(xy)
  yaws=[]
  for x in future:
   R=Quaternion(x['ego2global_rotation']).rotation_matrix;yaws.append(np.arctan2(R[1,0],R[0,0]))
  yaws=np.unwrap(yaws);heading=float(np.degrees(np.max(np.abs(yaws-yaws[0]))));travel=float(np.linalg.norm(i['gt_ego_fut_trajs'],axis=1).sum())
  # Historical labels are retained only to audit where old groups moved.
  previous='Stopped' if travel<.5 else 'Low-motion' if travel<3 else 'Turning' if heading>=30 else 'Intersection' if road['map_intersection_hit'] else 'Curved' if heading>10 else 'Straight'
  r={'sample_token':i['token'],'scene_token':i['scene_token'],'timestamp':i['timestamp'],'dataset_index':j,'GT_path_length_3s_m':travel,'GT_max_heading_change_3s_deg':heading,'actual_future_span_s':float(dt.sum()),'irregular_nominal_halfsecond_step':bool(np.any((dt<=.4)|(dt>=.6))),'GT_command':['right','left','straight'][int(i['gt_ego_fut_cmd'].argmax())],'legacy_mixed_scenario':legacy.get(i['token'],previous)}
  r.update(road)
  for cat in CATEGORIES:r['tag_'+cat]=r['scenario']==cat
  labels.append(r)
 savecsv('scenario_labels.csv',labels)
 savecsv('road_reclassification_frames.csv',[{k:r[k] for k in ['sample_token','scene_token','legacy_mixed_scenario','scenario','map_intersection_hit','map_centerline_distance_m','map_bend_deg_per_30m','road_geometry_low_support']} for r in labels])
 migration=[]
 for old in ['Straight','Curved','Intersection','Turning','Stopped','Low-motion']:
  row={'old_mixed_category':old,'n_frames':sum(r['legacy_mixed_scenario']==old for r in labels)}
  for cat in CATEGORIES:row[cat]=sum(r['legacy_mixed_scenario']==old and r['scenario']==cat for r in labels)
  migration.append(row)
 savecsv('road_reclassification.csv',migration)
 meta=geometry.protocol();meta.update(map_source=str(ROOT/'data/nuscenes/maps/expansion/boston-seaport.json'),map_sha256=sha(ROOT/'data/nuscenes/maps/expansion/boston-seaport.json'),n_low_support_frames=sum(r['road_geometry_low_support'] for r in labels))
 (OUT/'classification_protocol.json').write_text(json.dumps(meta,indent=2));return labels

class Collisions:
 def __init__(self):self.metric=PlanningMetric();self.checked=0;self.reference_checks=0
 def flags(self,traj,futures):
  # Disjoint enclosing circles imply disjoint rectangles. +1mm is conservative
  # for float32 rounding. The native polygon intersection still decides positives.
  use=[];egor=.5+np.hypot(self.metric.H,self.metric.W)/2+.001
  for k,b in enumerate(futures):
   if len(b)==0:use.append([]);continue
   radius=np.hypot(b[:,3],b[:,4])/2+egor
   dist2=((b[:,:2]-traj[k])**2).sum(1);selected=b[dist2<=radius**2]
   use.append(torch.tensor(selected,dtype=torch.float64).unsqueeze(0) if len(selected) else [])
  tr=torch.tensor(traj,dtype=torch.float32)
  flags=self.metric.evaluate_single_coll(tr,use).numpy().astype(bool);self.checked+=1
  # Test exact equality against the fully unfiltered native implementation.
  if self.checked%211==1:
   full=[torch.tensor(b,dtype=torch.float64).unsqueeze(0) for b in futures]
   ref=self.metric.evaluate_single_coll(tr,full).numpy().astype(bool);assert np.array_equal(flags,ref);self.reference_checks+=1
  return flags

def bootstrap_interval(rows,key,seed=0):
 scenes=sorted({r['scene_token'] for r in rows})
 if len(scenes)<2:return [None,None]
 sums=np.array([sum(float(r[key]) for r in rows if r['scene_token']==s) for s in scenes]);ns=np.array([sum(r['scene_token']==s for r in rows) for s in scenes]);rng=np.random.RandomState(seed);ix=rng.randint(0,len(scenes),(1000,len(scenes)));vals=sums[ix].sum(1)/ns[ix].sum(1);return np.percentile(vals,[2.5,97.5]).tolist()
def summarize(rows,filename="experiment1_planning_by_scenario.csv"):
 output=[]
 for grouping in ['primary']:
  for category in ['All']+CATEGORIES:
   rr=[r for r in rows if category=='All' or (r['scenario']==category if grouping=='primary' else r['tag_'+category])]
   if not rr:continue
   for m in METHODS:
    r={'grouping':grouping,'scenario':category,'method':m,'n_frames':len(rr),'n_scenes':len({x['scene_token'] for x in rr})}
    for key in ['L2_1s','L2_2s','L2_3s','endpoint_L2_3s','official_avg_L2','collision_1s_pct','collision_2s_pct','collision_3s_pct','official_avg_collision_pct','any_collision_3s_pct','L2_failure_ge_2m_pct','Avg_L2_m','Avg_Collision_pct','Avg_L2_failure_ge_2m_pct']:
     r[key]=float(np.mean([x[m+'_'+key] for x in rr]))
    r['median_L2_3s']=float(np.median([x[m+'_L2_3s'] for x in rr]));r['p90_L2_3s']=float(np.percentile([x[m+'_L2_3s'] for x in rr],90));r['n_any_collision']=sum(x[m+'_any_collision_3s_pct']>0 for x in rr)
    ci=bootstrap_interval(rr,m+'_L2_3s');r['L2_3s_scene_bootstrap_ci_low'],r['L2_3s_scene_bootstrap_ci_high']=ci
    r['median_Avg_L2_m']=float(np.median([x[m+'_Avg_L2_m'] for x in rr]));r['p90_Avg_L2_m']=float(np.percentile([x[m+'_Avg_L2_m'] for x in rr],90))
    ci=bootstrap_interval(rr,m+'_Avg_L2_m');r['Avg_L2_scene_bootstrap_ci_low'],r['Avg_L2_scene_bootstrap_ci_high']=ci
    delta=[dict(x,gain=x['zeroshot_Avg_L2_m']-x[m+'_Avg_L2_m']) for x in rr];ci=bootstrap_interval(delta,'gain');r['mean_L2_gain_over_zero']=float(np.mean([x['gain'] for x in delta]));r['paired_gain_scene_ci_low'],r['paired_gain_scene_ci_high']=ci
    r['gain_metric']='Avg_L2_m'
    output.append(r)
 savecsv(filename,output);return output

def add_average_metrics(row,method):
 row[method+'_Avg_L2_m']=float(np.mean([float(row[method+'_L2_'+str(k)+'s']) for k in [1,2,3]]))
 row[method+'_Avg_Collision_pct']=float(np.mean([float(row[method+'_collision_'+str(k)+'s_pct']) for k in [1,2,3]]))
 row[method+'_Avg_L2_failure_ge_2m_pct']=100.*(row[method+'_Avg_L2_m']>=2.)
 assert abs(row[method+'_Avg_L2_m']-float(row[method+'_official_avg_L2']))<1e-6
 assert abs(row[method+'_Avg_Collision_pct']-float(row[method+'_official_avg_collision_pct']))<1e-8

def average_protocol():
 return {'primary_L2':'Avg_L2_m','primary_collision':'Avg_Collision_pct','average_definition':'Mean of cumulative 1s, 2s and 3s metrics: (mean(first 2 steps) + mean(first 4 steps) + mean(first 6 steps))/3; then mean across identical complete-GT frames. Exact original planning_eval avg column.','collision_definition':'Original future-GT oriented-box collision per 0.5s; mask out steps where GT ego collides. Primary Avg Collision (%) = 100 * mean of prefix means over 2,4,6 steps, then mean over frames. Any-collision and 3s six-step means are supplementary.'}

def refresh_averages(reclassify=False):
 rows=list(csv.DictReader(open(OUT/'per_frame_planning.csv')))
 if reclassify:
  infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp'])
  labels=classify(infos,{r['sample_token'] for r in rows});by={r['sample_token']:r for r in labels};assert len(by)==len(rows)
 for row in rows:
  for key,value in list(row.items()):
   if value in ['True','False']:row[key]=value=='True'
   elif key not in ['sample_token','scene_token','scenario','GT_command']:
    try:
     number=float(value);row[key]=int(number) if number.is_integer() else number
    except (ValueError,TypeError):pass
  if reclassify:
   row.update(by[row['sample_token']])
   for key in list(row):
    if key.startswith('tag_') and key[4:] not in CATEGORIES:del row[key]
  for method in METHODS:add_average_metrics(row,method)
 savecsv('per_frame_planning.csv',rows);summarize(rows)
 sensitivity=[r for r in rows if not r.get('road_geometry_low_support',False)]
 summarize(sensitivity,'experiment1_map_support_sensitivity.csv')
 stats=json.loads((OUT/'experiment1_statistics.json').read_text());stats.update(average_protocol());stats.update(taxonomy='road_form_only',scenario_counts={c:sum(r['scenario']==c for r in rows) for c in CATEGORIES},n_low_map_support_frames=len(rows)-len(sensitivity))
 (OUT/'experiment1_statistics.json').write_text(json.dumps(stats,indent=2))
 print('Refreshed project Avg metrics for',len(rows),'frames; road categories',stats['scenario_counts'],'low map support',stats['n_low_map_support_frames'],flush=True)

def main():
 OUT.mkdir(exist_ok=True);plans=planning_cache();common=set.intersection(*(set(v) for v in plans.values()))
 cfg=Config.fromfile(str(CASE/'native_runtime/native_visualize_config.py'));dataset=build_dataset(cfg.data.val.eval_config);infos=dataset.data_infos
 labels=classify(infos,common);print('LABELS',{c:sum(r['scenario']==c for r in labels) for c in CATEGORIES},flush=True)
 collision=Collisions();rows=[];native_metric=PlanningMetric();validation=[]
 old={r['sample_token']:r for r in csv.DictReader(open(CASE/'planning_all_matched.csv'))}
 for num,label in enumerate(labels):
  r=dict(label);j=label['dataset_index'];info=infos[j];gt=info['gt_ego_fut_trajs'].cumsum(0);ann=dataset.get_ann_info(j);futures=[np.asarray(b).copy() for b in ann['fut_boxes']];assert len(futures)==6
  gtcoll=collision.flags(gt,futures)
  for k,flag in enumerate(gtcoll):r['GT_collision_'+TIMES[k]]=int(flag)
  for m in METHODS:
   pred=plans[m][info['token']];errors=np.linalg.norm(pred-gt,axis=-1);raw=collision.flags(pred,futures);adjusted=raw & ~gtcoll
   for seconds in [1,2,3]:
    r[m+'_L2_'+str(seconds)+'s']=float(errors[:seconds*2].mean());r[m+'_collision_'+str(seconds)+'s_pct']=float(adjusted[:seconds*2].mean()*100)
   r[m+'_endpoint_L2_3s']=float(errors[-1]);r[m+'_official_avg_L2']=float(np.mean([errors[:k].mean() for k in [2,4,6]]));r[m+'_official_avg_collision_pct']=float(np.mean([adjusted[:k].mean() for k in [2,4,6]])*100);r[m+'_any_collision_3s_pct']=float(adjusted.any()*100);r[m+'_L2_failure_ge_2m_pct']=float(errors.mean()>=2)*100
   add_average_metrics(r,m)
   for k,flag in enumerate(adjusted):r[m+'_collision_'+TIMES[k]]=int(flag)
   assert abs(r[m+'_L2_3s']-float(old[info['token']]['L2_'+m]))<1e-5
   # Native update flips x twice before collision evaluation; verify exact parity.
   if num in [0,100,500,1500,2500]:
    native_metric.reset();native_metric.update(torch.tensor(pred.copy()).unsqueeze(0),torch.tensor(gt.copy()).unsqueeze(0),torch.ones(1,6,2),[torch.tensor(b).unsqueeze(0) for b in futures]);native=native_metric.compute();assert np.array_equal(native['obj_box_col'].numpy().astype(bool),adjusted);assert np.allclose(native['L2'].numpy(),errors,atol=1e-5);validation.append({'sample_token':info['token'],'method':m,'native_update_equal':True})
  rows.append(r)
  if num%300==0:print('Evaluated',num,'/',len(labels),flush=True)
 savecsv('per_frame_planning.csv',rows);summary=summarize(rows)
 summarize([r for r in rows if not r['road_geometry_low_support']],'experiment1_map_support_sensitivity.csv')
 result={'common_identity_frames':len(common),'complete_3s_frames':len(rows),'scenario_counts':{c:sum(r['scenario']==c for r in rows) for c in CATEGORIES},'scene_count':len({r['scene_token'] for r in rows}),'original_metric_reference_checks':validation,'unfiltered_polygon_equality_checks':collision.reference_checks,'exact_circle_broadphase_calls':collision.checked,'collision_definition':'Original future-GT oriented-box collision per 0.5s; mask out steps where GT ego collides. Primary 3s rate = mean over six future steps and frames. Any-collision rate separately reported.','metric_source_sha256':sha(ROOT/'projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py')}
 result.update(average_protocol());result.update(taxonomy='road_form_only',n_low_map_support_frames=sum(r['road_geometry_low_support'] for r in rows))
 (OUT/'experiment1_statistics.json').write_text(json.dumps(result,indent=2));print('EXPERIMENT 1 DONE',json.dumps(result),flush=True)
if __name__=='__main__':
 if '--reclassify-roads' in sys.argv:refresh_averages(reclassify=True)
 elif '--refresh-averages' in sys.argv:refresh_averages()
 else:main()
