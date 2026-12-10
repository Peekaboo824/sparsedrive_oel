#!/usr/bin/env python
"""No perception/motion GT: continuous self-consistency and native Evo replay."""
import json,hashlib,sys
from pathlib import Path
from mmcv import Config
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];ROOT=CASE.parent;TOPK=OUT.parent/'topk_analysis';sys.path.insert(0,str(CASE));from analyze import load

def main():
 previous=json.loads((TOPK/'protocol.json').read_text());cfg=Config.fromfile(str(TOPK/'runtime_config.py'));cfg.work_dir=str(OUT);cfg.data.test.work_dir=str(OUT);cfg.dump(str(OUT/'runtime_config.py'))
 infos=sorted(load(previous['annotation'])['infos'],key=lambda r:r['timestamp']);pairs=[]
 for j,(a,b) in enumerate(zip(infos,infos[1:])):
  dt=(b['timestamp']-a['timestamp'])/1e6
  if a['scene_token']==b['scene_token'] and .4<dt<.6:pairs.append({'index':j,'next_index':j+1,'sample_token':a['token'],'next_sample_token':b['token'],'scene_token':a['scene_token'],'dt_s':dt})
 p={k:previous[k] for k in ['annotation','checkpoints','scene_indices','worker_scenes','worker_frames','n_frames','n_scenes','input_manifest']}
 p.update(primary_K=10,entropy_threshold=.2,pseudo_raw_confidence_threshold=.4,spatial_match_distance_strict_m=2.,eligible_frame_pairs=len(pairs),pair_selection='Only same scene and 0.4<dt<0.6; no perception/motion/ego-future GT validity or GT identity matching.',primary_metric='Native unweighted per-frame mean-coordinate L1 over successful raw-confidence-gated nearest-neighbor pseudo matches, then mean over nonempty eligible frames; report missingness, used-agent counts and match coverage. Also L2.',GT_policy='No detection GT boxes/classes/identities, agent future GT trajectories/masks, or GT matching used for model inference, agent selection, pseudo association, or residuals. Ego navigation command is retained solely for the native planning entropy gate. Sensor poses/calibration provide coordinate transforms.',native_replay='Frozen checkpoint eval mode, no-grad; real get_evo_loss called directly after each chronological current forward. Native function deep-copies the current head, sets the copy eval and forwards next image. Captured per-frame residuals are checked against native loss and F.l1_loss calls. Not a train-mode or optimizer update reproduction.',native_timestamp_behavior='Preserve native code verbatim: data_next is a shallow copy of data_t and updates img_metas/projection_mat/image_wh, but not top-level timestamp. Record teacher timestamp and actual next timestamp; do not silently fix the existing implementation.',continuous_protocol='Same geometry/confidence/entropy/NN/L1 rules, with the actual continuous next-frame detections from the previously captured raw 900-query outputs. No GT associations.',no_match='A native empty batch returns zero for autograd plumbing. In evaluation, absent valid targets or matches yields N/A and counts toward noncoverage, never zero conditional error.',frozen_thresholds='K=10, entropy>0.2, raw next confidence>0.4, nearest distance<2m. Do not retune after reading results.',pairs=pairs)
 (OUT/'protocol.json').write_text(json.dumps(p,indent=2));print(json.dumps({k:v for k,v in p.items() if k not in ['pairs','input_manifest','scene_indices','worker_scenes']},indent=2))
if __name__=='__main__':main()
