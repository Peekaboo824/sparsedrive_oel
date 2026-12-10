#!/usr/bin/env python
"""Independent input-integrity, token, trajectory, metric and figure checks."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent;CASE=SCENARIO.parent;ROOT=CASE.parent
sys.path.insert(0,str(CASE));from analyze import load


def read(p):return list(csv.DictReader(open(p)))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()


def main():
 for f in OUT.glob('*.py'):compile(f.read_text(),str(f),'exec')
 plan=json.loads((OUT/'evaluation_plan.json').read_text());v=json.loads((OUT/'source_metric_validation.json').read_text());assert v['finished'];fallback=json.loads((OUT/'single_scene_fallback_manifest.json').read_text());fallback_scenes=set(fallback['fallback_scene_tokens'])
 infos=sorted(load(plan['annotation'])['infos'],key=lambda r:r['timestamp']);source=read(OUT/'source_per_frame_planning.csv');target=read(SCENARIO/'per_frame_planning.csv');labels=read(OUT/'source_scenario_labels.csv');summary=read(OUT/'combined_domain_planning.csv');by={r['sample_token']:r for r in source};bylabels={r['sample_token']:r for r in labels};assert len(source)==len(by)==len(labels)==13066 and set(by)==set(bylabels);assert len(target)==3159
 inferred=[];checked=0
 for scene,indices in plan['scene_indices'].items():
  path=(OUT/'batch1_smoke/scene_outputs' if scene in fallback_scenes else OUT/'scene_outputs')/(scene+'.npz');z=dict(np.load(path));expected=[infos[j]['token'] for j in indices];assert z['sample_tokens'].tolist()==expected;assert z['indices'].tolist()==indices;inferred.extend(expected)
  assert np.array_equal(z['final_planning'],z['planning'][np.arange(len(indices)),z['post_logits'].argmax(-1)])
  assert z['final_planning'].shape==(len(indices),6,2) and z['planning'].shape==(len(indices),6,6,2);assert np.isfinite(z['planning']).all();assert np.isfinite(z['raw_logits']).all()
  for k,j in enumerate(indices):
   i=infos[j];t=i['token'];assert int(z['timestamps'][k])==i['timestamp'];assert int(z['GT_command'][k])==int(np.argmax(i['gt_ego_fut_cmd']))
   if not np.all(i['gt_ego_fut_masks']):assert t not in by;continue
   r=by[t];gt=i['gt_ego_fut_trajs'].cumsum(0);e=np.linalg.norm(z['final_planning'][k]-gt,axis=-1)
   assert abs(float(r['corrected_Avg_L2_m'])-np.mean([e[:s].mean() for s in [2,4,6]]))<1e-6
   assert r['scenario']==bylabels[t]['scenario'];hit=r['map_intersection_hit']=='True';bend=float(r['map_bend_deg_per_30m']);assert r['scenario']==('Intersection' if hit else 'Curved' if bend>10 else 'Straight')
   gtflags=np.array([int(float(r['GT_collision_step'+str(s)])) for s in range(6)],bool)
   for method in ['corrected','legacy']:
    flags=np.array([int(float(r[method+'_collision_step'+str(s)])) for s in range(6)],bool);assert not np.any(flags&gtflags)
    assert abs(float(r[method+'_Avg_Collision_pct'])-np.mean([flags[:s].mean() for s in [2,4,6]])*100)<1e-9
    assert abs(float(r[method+'_Avg_L2_m'])-np.mean([float(r[method+'_L2_'+str(s)+'s_m']) for s in [1,2,3]]))<1e-6
   checked+=1
 assert len(inferred)==len(set(inferred))==15364;assert checked==13066;assert len(plan['scene_indices'])==383
 cats=['All','Straight','Curved','Intersection'];methods=['source','zeroshot','planning_only','oel'];assert len(summary)==16;lookup={(r['scenario'],r['setting']):r for r in summary}
 for method in methods:
  data=source if method=='source' else target;prefix='corrected' if method=='source' else method
  for cat in cats:
   rr=[r for r in data if cat=='All' or r['scenario']==cat];s=lookup[(cat,method)];assert len(rr)==int(s['n_frames']);assert len({r['scene_token'] for r in rr})==int(s['n_scenes'])
   for metric in ['Avg_L2_m','Avg_Collision_pct']:
    assert abs(np.mean([float(r[prefix+'_'+metric]) for r in rr])-float(s[metric]))<1e-12
    assert float(s[metric+'_ci_low'])<=float(s[metric])<=float(s[metric+'_ci_high'])
  for metric in ['Avg_L2_m','Avg_Collision_pct']:
   weighted=sum(float(lookup[(c,method)][metric])*int(lookup[(c,method)]['n_frames']) for c in cats[1:])/len(data);assert abs(weighted-float(lookup[('All',method)][metric]))<1e-12
 # Boston values must match the previous three-method summary exactly.
 old=[r for r in read(SCENARIO/'experiment1_planning_by_scenario.csv') if r['grouping']=='primary']
 for r in old:
  for metric in ['Avg_L2_m','Avg_Collision_pct']:assert abs(float(r[metric])-float(lookup[(r['scenario'],r['method'])][metric]))<1e-12
 for path,record in plan['input_manifest'].items():
  p=Path(path);assert p.stat().st_size==record['bytes'] and p.stat().st_mtime_ns==record['mtime_ns'],path;assert sha(p)==record['sha256'],path
 for stem in ['experiment1_planning','experiment1_planning_by_deployment']:
  with Image.open(SCENARIO/'figures'/(stem+'.png')) as im:im.verify()
  assert (SCENARIO/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF');assert '<svg' in (SCENARIO/'figures'/(stem+'.svg')).read_text()
 assert len(v['native_update_checks'])>=20 and v['unfiltered_native_polygon_checks']>=180
 result={'status':'passed','source_inferred_frames_verified_by_sample_token':len(inferred),'source_complete_GT_frames_independently_recomputed':checked,'source_scenes':383,'target_frames':len(target),'target_scenes':94,'source_road_counts':{c:sum(r['scenario']==c for r in source) for c in cats[1:]},'source_role':'training-scene reference, not held-out','all_16_aggregate_rows_verified':True,'Boston_original_metrics_unchanged':True,'input_SHA256_and_stats_unchanged':True,'native_metric_update_checks':len(v['native_update_checks']),'unfiltered_collision_checks':v['unfiltered_native_polygon_checks'],'fallback_scenes':len(fallback_scenes),'figures_verified':['experiment1_planning','experiment1_planning_by_deployment']}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
