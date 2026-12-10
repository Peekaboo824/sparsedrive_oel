#!/usr/bin/env python
"""Native GT planning metrics and map-only road forms for Singapore reference.
Can watch atomic per-scene inference outputs while independent GPU jobs run.
"""
import argparse,csv,json,sys,time,os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from shapely.ops import unary_union
from shapely.prepared import prep
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent;ROOT=SCENARIO.parents[1]
sys.path.insert(0,str(SCENARIO))
from evaluate_planning import Collisions,PlanningMetric,Config,build_dataset,torch,sha
from road_geometry import RoadGeometry,NuScenesMap,RESOLUTION_M


class MapRoadGeometry(RoadGeometry):
 def __init__(self,root,map_name):
  self.map=NuScenesMap(dataroot=str(root/'data/nuscenes'),map_name=map_name)
  polygons=[self.map.extract_polygon(r['polygon_token']) for r in self.map.road_segment if r['is_intersection']]
  self.repaired=sum(not p.is_valid for p in polygons);self.intersections=unary_union([p if p.is_valid else p.buffer(0) for p in polygons]);self.prepared=prep(self.intersections);self.n_intersections=len(polygons)
  self.lanes={};points=[];self.lane_ids=[];self.point_ids=[]
  tokens=[r['token'] for r in self.map.lane if r['lane_type']=='CAR']
  for token,raw in self.map.discretize_lanes(tokens,RESOLUTION_M).items():
   p=np.asarray(raw,dtype=np.float64)
   if len(p)<2:continue
   p=p[np.r_[True,np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)>1e-7]]
   if len(p)<2:continue
   s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
   self.lanes[token]=(p,s,np.unwrap(p[:,2]));points.append(p[:,:2]);self.lane_ids.extend([token]*len(p));self.point_ids.extend(range(len(p)))
  self.tree=cKDTree(np.concatenate(points))


def write(path,rows):
 if not rows:return
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');args=parser.parse_args()
 torch.set_num_threads(1);cfg=Config.fromfile(str(OUT/'source_runtime_config.py'));dataset=build_dataset(cfg.data.test);infos=dataset.data_infos
 plan=json.loads((OUT/'evaluation_plan.json').read_text());assert len(infos)==plan['n_frames'];index={i['token']:j for j,i in enumerate(infos)}
 geometries={name:MapRoadGeometry(ROOT,name) for name in sorted({i['map_location'] for i in infos})}
 labels=[]
 for j,i in enumerate(infos):
  if not np.all(i['gt_ego_fut_masks']):continue
  future=infos[j:j+7];assert len(future)==7 and all(x['scene_token']==i['scene_token'] for x in future)
  xy=np.array([x['ego2global_translation'][:2] for x in future]);road=geometries[i['map_location']].classify(xy)
  labels.append(dict(sample_token=i['token'],scene_token=i['scene_token'],map_location=i['map_location'],dataset_index=j,timestamp=i['timestamp'],**road))
 assert len(labels)==plan['n_full_future_GT_frames'];bylabel={r['sample_token']:r for r in labels};write(OUT/'source_scenario_labels.csv',labels)
 maps={name:{'intersection_polygons':g.n_intersections,'CAR_lanes':len(g.lanes),'map_sha256':sha(ROOT/'data/nuscenes/maps/expansion'/(name+'.json'))} for name,g in geometries.items()}
 (OUT/'source_classification_protocol.json').write_text(json.dumps({'same_algorithm_as_Boston':True,'base_source':str(SCENARIO/'road_geometry.py'),'map_geometry':maps,'categories':['Straight','Curved','Intersection'],'thresholds':{'resolution_m':.5,'window_m':30.,'curved_heading_variation_deg_per_30m_above':10.}},indent=2))
 dest=OUT/'scene_metrics';dest.mkdir(exist_ok=True);processed=set();rows=[];collision=Collisions();native_checks=[]
 if (OUT/'source_metric_validation.json').exists():
  previous=json.loads((OUT/'source_metric_validation.json').read_text());native_checks=previous.get('native_update_checks',[]);collision.reference_checks=previous.get('unfiltered_native_polygon_checks',0)
 for path in dest.glob('*.csv'):
  if path.name.endswith('.tmp.csv'):continue
  rr=list(csv.DictReader(open(path)));rows.extend(rr);processed.add(path.stem)
 print('SOURCE CLASSIFIED',len(labels),{c:sum(r['scenario']==c for r in labels) for c in ['Straight','Curved','Intersection']},'resumed scene metrics',len(processed),flush=True)
 while len(processed)<plan['n_scenes']:
  available=sorted(p for p in (OUT/'scene_outputs').glob('*.npz') if not p.name.endswith('.tmp.npz') and p.stem not in processed)
  for path in available:
   z=dict(np.load(path));token_scene=path.stem;rr=[]
   expected=[infos[j]['token'] for j in plan['scene_indices'][token_scene]];assert z['sample_tokens'].tolist()==expected
   for k,t in enumerate(expected):
    j=index[t];i=infos[j];assert int(z['indices'][k])==j and int(z['timestamps'][k])==i['timestamp']
    if t not in bylabel:continue
    r=dict(bylabel[t]);gt=i['gt_ego_fut_trajs'].cumsum(0);futures=[np.asarray(b).copy() for b in dataset.get_ann_info(j)['fut_boxes']];gtcoll=collision.flags(gt,futures)
    for step,flag in enumerate(gtcoll):r['GT_collision_step'+str(step)]=int(flag)
    for method,key in [('corrected','final_planning'),('legacy','legacy_final_planning')]:
     pred=z[key][k];e=np.linalg.norm(pred-gt,axis=-1);flags=collision.flags(pred,futures)&~gtcoll
     for sec in [1,2,3]:r[method+'_L2_'+str(sec)+'s_m']=float(e[:2*sec].mean());r[method+'_collision_'+str(sec)+'s_pct']=float(flags[:2*sec].mean()*100)
     r[method+'_Avg_L2_m']=float(np.mean([e[:s].mean() for s in [2,4,6]]));r[method+'_Avg_Collision_pct']=float(np.mean([flags[:s].mean() for s in [2,4,6]])*100)
     r[method+'_any_collision_pct']=float(flags.any()*100)
     for step,flag in enumerate(flags):r[method+'_collision_step'+str(step)]=int(flag)
     if method=='corrected' and len(rows)+len(rr)<20:
      native=PlanningMetric();native.update(torch.tensor(pred.copy()).unsqueeze(0),torch.tensor(gt.copy()).unsqueeze(0),torch.ones(1,6,2),[torch.tensor(b).unsqueeze(0) for b in futures]);value=native.compute()
      assert np.allclose(value['L2'].numpy(),e,atol=1e-5) and np.array_equal(value['obj_box_col'].numpy().astype(bool),flags)
      native_checks.append({'sample_token':t,'native_L2_and_collision_equal':True})
    rr.append(r)
   temp=dest/(token_scene+'.tmp.csv');write(temp,rr)
   if rr:os.replace(temp,dest/(token_scene+'.csv'))
   else:(dest/(token_scene+'.csv')).write_text('sample_token\n')
   rows.extend(rr);processed.add(token_scene)
   progress={'processed_scenes':len(processed),'total_scenes':plan['n_scenes'],'evaluated_valid_frames':len(rows),'total_valid_frames':len(labels),'native_update_checks':len(native_checks),'unfiltered_native_polygon_checks':collision.reference_checks}
   (OUT/'metric_progress.json').write_text(json.dumps(progress,indent=2))
   if len(processed)%10==0:print(json.dumps(progress),flush=True)
  if len(processed)==plan['n_scenes']:break
  if not args.watch:raise RuntimeError('Source inference incomplete; use --watch or finish GPU jobs first.')
  time.sleep(5)
 assert len(rows)==len(labels);assert len({r['sample_token'] for r in rows})==len(rows)
 rows.sort(key=lambda r:int(r['dataset_index']));write(OUT/'source_per_frame_planning.csv',rows)
 result={'n_inferred_frames':plan['n_frames'],'n_evaluated_complete_GT_frames':len(rows),'n_scenes':plan['n_scenes'],
         'scenario_counts':{c:sum(r['scenario']==c for r in rows) for c in ['Straight','Curved','Intersection']},
         'native_update_checks':native_checks,'unfiltered_native_polygon_checks':collision.reference_checks,
         'role':plan['evaluation_role'],'decoder_primary':'correct_ego_box_offset=True, same as existing Zero-shot deployment','finished':True}
 (OUT/'source_metric_validation.json').write_text(json.dumps(result,indent=2));print('SOURCE METRICS COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':main()
