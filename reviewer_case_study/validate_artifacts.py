#!/usr/bin/env python
"""Validate scientific invariants, real image artifacts and original-input hashes."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from analyze import ROOT,OUT,load,PATHS

def rows(n):return list(csv.DictReader(open(OUT/n)))
def main():
 checks=[]
 for p in OUT.glob('*.py'):compile(p.read_text(),str(p),'exec')
 s=json.loads((OUT/'statistics.json').read_text());allr=rows('planning_all_matched.csv');c=rows('planning_candidates.csv');r=rows('case_study_ranking.csv');recs=rows('recommended_cases.csv');agents=rows('agent_metrics.csv')
 assert len(allr)==s['common_identity_samples'];assert sum(x['valid_ego_3s']=='True' for x in allr)==s['valid_3s_samples']
 assert len(c)==s['planning_candidates']==len(r);assert len({x['sample_token'] for x in c})==len(c)
 for x in c:
  assert float(x['L2_zeroshot'])>=s['thresholds']['zeroshot_min_q90'];assert float(x['L2_oel'])<=s['thresholds']['oel_max_q30'];assert float(x['L2_improvement'])>=3;assert float(x['Relative_improvement'])>=.5
 assert len({x['scene_token'] for x in recs})==len(recs)
 assert sum(x['secondary_pass']=='True' for x in r)==s['secondary_pass'];assert sum(x['strong_joint_pass']=='True' for x in r)==s['strong_joint_pass']
 checks.append('Counts, strict thresholds, token uniqueness, scene deduplication and evidence tiers agree')
 infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];lookup={i['token']:i for i in infos};maps={m:load(OUT/(m+'_compact_v3.pkl'))['samples'] for m in PATHS}
 for x in c:
  t=x['sample_token'];gt=lookup[t]['gt_ego_fut_trajs'].cumsum(0)
  for m in maps:
   val=float(np.linalg.norm(maps[m][t]['final_planning']-gt,axis=-1).mean());assert abs(val-float(x['L2_'+m]))<2e-6
 for a in agents:
  t=a['sample_token'];gi=int(a['gt_index']);assert int(lookup[t]['instance_inds'][gi])==int(a['instance_index']);assert lookup[t]['gt_agent_fut_masks'][gi,:6].all()
 checks.append('Candidate planning metrics independently recompute from saved trajectories and converter GT')
 nimages=0
 for x in recs:
  d=OUT/'visualizations'/x['sample_token']
  for name in ['comparison.png','comparison_full.png','camera_mosaic.jpg','front_camera_original.jpg','sequence.gif']:
   with Image.open(d/name) as im:im.verify()
   nimages+=1
  for name in ['comparison.pdf','comparison_full.pdf']:assert (d/name).read_bytes().startswith(b'%PDF')
  assert len(json.loads((d/'camera_sources.json').read_text()))==6
  seq=json.loads((d/'sequence_tokens.json').read_text());assert all(lookup[z['sample_token']]['scene_token']==x['scene_token'] for z in seq)
 with Image.open(OUT/'visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/comparison_control_agent_6157.png') as im:im.verify()
 checks.append('All eight comparison/full-BEV figures, PDFs, cameras, GIFs and control-agent figure exist and open')
 # Check immutable project inputs against the manifest generated before final output.
 manifest=json.loads((OUT/'input_manifest.json').read_text())
 for x in manifest:
  p=Path(x['path']);assert p.stat().st_size==x['bytes'];assert p.stat().st_mtime_ns==x['mtime_ns']
  h=hashlib.sha256()
  with open(p,'rb') as f:
   for b in iter(lambda:f.read(8<<20),b''):h.update(b)
  assert h.hexdigest()==x['sha256'],str(p)
 checks.append('All manifest-recorded original results, weights, configs and source files have unchanged SHA256')
 assert (OUT/'summary.md').stat().st_size>10000
 result={'status':'passed','checks':checks,'planning_candidates':len(c),'secondary_pass':s['secondary_pass'],'strong_joint_pass':s['strong_joint_pass'],'distinct_gallery_scenes':len(recs),'required_images_checked':nimages,'original_files_hash_verified':len(manifest)}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
