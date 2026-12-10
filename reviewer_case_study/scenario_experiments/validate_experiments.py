#!/usr/bin/env python
"""Validate the three experiments' identities, definitions, metrics and artifacts."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));from analyze import load,pose,match,PATHS
METHODS=list(PATHS);CATS=['Straight','Curved','Intersection']
def rows(n):return list(csv.DictReader(open(OUT/n)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 for p in OUT.glob('*.py'):compile(p.read_text(),str(p),'exec')
 labels=rows('scenario_labels.csv');planning=rows('per_frame_planning.csv');s=json.loads((OUT/'experiment1_statistics.json').read_text());s2=json.loads((OUT/'experiment2_statistics.json').read_text());e1=rows('experiment1_planning_by_scenario.csv');e2=rows('experiment2_consistency_by_scenario.csv');agents=rows('per_agent_consistency_with_scenario.csv');case=json.loads((OUT/'experiment3_manifest.json').read_text());selected=json.loads((OUT/'representative_case.json').read_text())
 assert len(labels)==len(planning)==s['complete_3s_frames']==3159;bylabel={r['sample_token']:r for r in labels};byplan={r['sample_token']:r for r in planning};assert len(bylabel)==len(byplan)==len(labels)
 assert set(s['scenario_counts'])==set(CATS) and sum(s['scenario_counts'].values())==len(labels)
 assert s['taxonomy']=='road_form_only'
 assert set(r['scenario'] for r in e1)==set(['All']+CATS)
 assert set(r['scenario'] for r in e2)==set(['All']+CATS)
 for r in labels:
  hit=r['map_intersection_hit']=='True';bend=float(r['map_bend_deg_per_30m'])
  expected='Intersection' if hit else 'Curved' if bend>10 else 'Straight';assert r['scenario']==expected
  assert sum(r['tag_'+cat]=='True' for cat in CATS)==1
  assert abs(float(r['map_window_heading_variation_deg'])*30/float(r['map_window_length_m'])-bend)<1e-8
 for r in planning:
  assert r['scenario']==bylabel[r['sample_token']]['scenario']
  for m in METHODS:
   bits=np.array([int(float(r[m+'_collision_'+k])) for k in ['0p5','1p0','1p5','2p0','2p5','3p0']]);gt=np.array([int(float(r['GT_collision_'+k])) for k in ['0p5','1p0','1p5','2p0','2p5','3p0']]);assert not np.any(bits & gt)
   for seconds in [1,2,3]:assert abs(bits[:2*seconds].mean()*100-float(r[m+'_collision_'+str(seconds)+'s_pct']))<1e-8
   assert abs(np.mean([float(r[m+'_L2_'+str(k)+'s']) for k in [1,2,3]])-float(r[m+'_Avg_L2_m']))<1e-8
   assert abs(np.mean([bits[:k].mean()*100 for k in [2,4,6]])-float(r[m+'_Avg_Collision_pct']))<1e-8
   assert float(r[m+'_Avg_L2_failure_ge_2m_pct'])==100.*(float(r[m+'_Avg_L2_m'])>=2.)
   assert abs(bits.mean()*100-float(r[m+'_collision_3s_pct']))<1e-8;assert bits.any()*100==float(r[m+'_any_collision_3s_pct'])
 for m in METHODS:
  n=sum(int(r['n_frames']) for r in e1 if r['grouping']=='primary' and r['scenario']!='All' and r['method']==m);assert n==len(labels)
  for cat in ['All']+CATS:
   rr=[r for r in planning if cat=='All' or r['scenario']==cat];r=next(r for r in e1 if r['grouping']=='primary' and r['scenario']==cat and r['method']==m)
   assert len(rr)==int(r['n_frames'])
   for k in ['L2_3s','collision_3s_pct','any_collision_3s_pct','Avg_L2_m','Avg_Collision_pct','Avg_L2_failure_ge_2m_pct']:assert abs(np.mean([float(x[m+'_'+k]) for x in rr])-float(r[k]))<1e-7
 assert len(s['original_metric_reference_checks'])==15 and all(r['native_update_equal'] for r in s['original_metric_reference_checks']);assert s['unfiltered_polygon_equality_checks']>=60
 assert s['primary_L2']=='Avg_L2_m' and s['primary_collision']=='Avg_Collision_pct'
 assert s2['primary_planning_metric']=='project_Avg_L2_m'
 # GT identities and independently computed residuals.
 infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={i['token']:i for i in infos};seen=set()
 plans=load(OUT/'aligned_plans.pkl')['plans']
 for t,row in byplan.items():
  gt=by[t]['gt_ego_fut_trajs'].cumsum(0)
  for m in METHODS:
   errors=np.linalg.norm(plans[m][t]-gt,axis=-1);avg=sum(float(errors[:k].mean()) for k in [2,4,6])/3
   assert abs(avg-float(row[m+'_Avg_L2_m']))<1e-6
 # Reclassification must conserve every per-frame value and identity.
 old={r['sample_token']:r for r in csv.DictReader(open(OUT/'legacy_mixed_classification/per_frame_planning.csv'))};assert set(old)==set(byplan)
 for t,r in byplan.items():
  for key,value in old[t].items():
   if key.startswith(tuple(m+'_' for m in METHODS)) or key.startswith('GT_collision_'):assert float(r[key])==float(value)
 from road_geometry import RoadGeometry
 geometry=RoadGeometry(ROOT);ordered=sorted(infos,key=lambda i:i['timestamp']);indices={r['token']:j for j,r in enumerate(ordered)}
 for t,r in bylabel.items():
  j=indices[t];xy=np.array([i['ego2global_translation'][:2] for i in ordered[j:j+7]]);computed=geometry.classify(xy)
  assert computed['scenario']==r['scenario'] and computed['map_lane_token']==r['map_lane_token']
  assert abs(computed['map_bend_deg_per_30m']-float(r['map_bend_deg_per_30m']))<1e-8
 audit=rows('road_reclassification.csv')
 for r in audit:
  selected_rows=[v for t,v in bylabel.items() if old[t]['scenario']==r['old_mixed_category']]
  assert len(selected_rows)==int(r['n_frames'])==sum(int(r[cat]) for cat in CATS)
  for cat in CATS:assert sum(v['scenario']==cat for v in selected_rows)==int(r[cat])
 for m in METHODS:
  allrow=next(r for r in e1 if r['scenario']=='All' and r['method']==m)
  for key in ['Avg_L2_m','Avg_Collision_pct']:
   weighted=sum(float(r[key])*int(r['n_frames']) for r in e1 if r['scenario'] in CATS and r['method']==m)/len(planning)
   assert abs(weighted-float(allrow[key]))<1e-12
 for r in agents:
  t=r['sample_token'];nt=r['next_sample_token'];i=by[t];n=by[nt];iid=int(r['instance_index']);gi=int(r['gt_index']);ng=int(r['next_gt_index']);key=(r['threshold'],t,iid);assert key not in seen;seen.add(key)
  assert i['scene_token']==n['scene_token']==r['scene_token'];assert i['instance_inds'][gi]==n['instance_inds'][ng]==iid;assert r['scenario']==bylabel[t]['scenario'];assert np.allclose(n['gt_boxes'][ng,:2],[float(r['next_gt_x']),float(r['next_gt_y'])],atol=1e-8)
  for m in METHODS:
   assert abs(float(r[m+'_planning_L2'])-float(byplan[t][m+'_Avg_L2_m']))<1e-8
   assert abs(float(r[m+'_planning_Avg_Collision_pct'])-float(byplan[t][m+'_Avg_Collision_pct']))<1e-8
   pred=np.array([float(r[m+'_prediction_x']),float(r[m+'_prediction_y'])]);det=np.array([float(r[m+'_next_detection_x']),float(r[m+'_next_detection_y'])]);assert abs(np.linalg.norm(pred-det)-float(r[m+'_consistency_L2']))<1e-8
 for threshold in ['0.2','0.05']:
  expected=sum(r['threshold']==threshold for r in agents)
  for m in METHODS:
   actual=sum(int(r['n_common_gt_agent_pairs']) for r in e2 if r['grouping']=='primary' and r['scenario']!='All' and r['threshold']==threshold and r['method']==m);assert actual==expected
   allrow=next(r for r in e2 if r['grouping']=='primary' and r['scenario']=='All' and r['threshold']==threshold and r['method']==m);assert int(allrow['n_common_gt_agent_pairs'])==expected
 for r in e2:
  tokens={a['sample_token'] for a in agents if a['threshold']==r['threshold'] and (r['scenario']=='All' or (a['scenario']==r['scenario'] if r['grouping']=='primary' else bylabel[a['sample_token']]['tag_'+r['scenario']]=='True'))}
  if not tokens:continue
  m=r['method'];assert abs(np.mean([float(byplan[t][m+'_Avg_L2_m']) for t in tokens])-float(r['planning_L2_same_frames']))<1e-8
  assert abs(np.mean([float(byplan[t][m+'_Avg_Collision_pct']) for t in tokens])-float(r['planning_Avg_Collision_pct_same_frames']))<1e-8
 # Real representative meets exactly the stated user-oriented joint rule.
 assert float(selected['zeroshot_planning_L2'])>=2 and float(selected['oel_planning_L2'])<=1;assert float(selected['consistency_gain_over_zero'])>=.2 and float(selected['prediction_GT_gain_over_zero'])>=.2;assert float(selected['oel_any_collision_3s_pct'])==0
 assert selected['passes_user_case_requirements'] is True;assert s2['primary_case_count']==0 and case['threshold']==.05
 assert case['scenario']==selected['scenario']==bylabel[case['sample_token']]['scenario']
 t=case['sample_token'];nt=case['next_sample_token'];i=by[t];n=by[nt];T=np.linalg.inv(pose(n))@pose(i);base=Path(case['figure_pdf']).parent;align=list(csv.DictReader(open(base/'native_alignment.csv')))
 for m in METHODS:
  data=load(base/'inputs'/(m+'_aligned_cpu.pkl'));j=int(next(r['dataset_index'] for r in align if r['method']==m and r['sample_token']==t));nj=int(next(r['dataset_index'] for r in align if r['method']==m and r['sample_token']==nt));a=data[j]['img_bbox'];b=data[nj]['img_bbox'];a={k:v.numpy() if hasattr(v,'numpy') else v for k,v in a.items()};b={k:v.numpy() if hasattr(v,'numpy') else v for k,v in b.items()};cm=match(i,a,.05)[1];nm=match(n,b,.05)[1];gi=int(selected['gt_index']);ng=int(selected['next_gt_index']);pi=cm[gi][0];ni=nm[ng][0];mode=int(a['trajs_score'][pi].argmax());p=(T@np.r_[a['trajs_3d'][pi,mode,0],0,1])[:2];e=np.linalg.norm(p-b['boxes_3d'][ni,:2]);metric=next(r for r in case['metrics'] if r['method']==m);assert abs(e-metric['Consistency_L2_m'])<1e-6
  gt=i['gt_ego_fut_trajs'].cumsum(0);errors=np.linalg.norm(a['final_planning']-gt,axis=-1);assert abs(sum(float(errors[:k].mean()) for k in [2,4,6])/3-metric['Planning_Avg_L2_m'])<1e-6
  assert abs(float(byplan[t][m+'_Avg_Collision_pct'])-metric['Planning_Avg_Collision_pct'])<1e-8
  assert abs(np.linalg.norm(a['final_planning']-gt,axis=-1).mean()-metric['Planning_L2_3s_m'])<1e-5
 native_images=0
 for r in align:
  for kind in ['bev_gt','bev_pred','cam_pred','combine']:
   p=base/'native'/r['method']/kind/('%04d.jpg'%int(r['dataset_index']))
   with Image.open(p) as im:im.verify()
   native_images+=1
 assert native_images==24
 for p,h in case['native_source_sha256_unchanged'].items():assert sha(p)==h
 assert sha(ROOT/'projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py')==s['metric_source_sha256']
 for stem in ['experiment1_planning','experiment2_consistency','scenario_classification_examples']:
  with Image.open(OUT/'figures'/(stem+'.png')) as im:im.verify()
  assert (OUT/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF')
 with Image.open(case['figure_png']) as im:im.verify()
 assert Path(case['figure_pdf']).read_bytes().startswith(b'%PDF');assert case['manual_GT_max_discrepancy_m']<.1
 assert (OUT/'summary.md').stat().st_size>5000
 # Original result stat is pinned by the independently cached alignment signature.
 sig=load(OUT/'aligned_plans.pkl')['signature']
 for m,p in PATHS.items():assert sig[m][1:]==[p.stat().st_size,p.stat().st_mtime_ns]
 result={'status':'passed','taxonomy':'road_form_only','reclassification_preserved_all_per_frame_metrics':True,'road_geometry_labels_recomputed':len(labels),'three_road_classes_weighted_back_to_All':True,'primary_planning_metric':'project_Avg_L2_m','primary_collision_metric':'project_Avg_Collision_pct','average_metrics_independently_recomputed_from_aligned_raw_plans_and_collision_flags':True,'experiments_completed':3,'planning_frames':len(planning),'scenarios':s['scenario_counts'],'metric_native_update_checks':len(s['original_metric_reference_checks']),'unfiltered_collision_checks':s['unfiltered_polygon_equality_checks'],'consistency_agent_pair_rows_verified':len(agents),'representative_sample_token':t,'case_raw_predictions_and_GT_verified':True,'native_images_verified':native_images,'original_result_stat_unchanged':True,'original_visualization_and_metric_sources_unchanged':True}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
