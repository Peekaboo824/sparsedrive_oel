#!/usr/bin/env python
"""Freeze the attention Top-K protocols before new checkpoint inference."""
import csv,hashlib,json,sys
from pathlib import Path
from mmcv import Config
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];ROOT=CASE.parent
sys.path.insert(0,str(CASE));from analyze import load,PATHS

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 metadata=json.loads((CASE/'checkpoint_metadata.json').read_text());cfg=Config.fromstring(metadata['oel']['config'],'.py')
 def fix(v):
  if isinstance(v,dict):return {k:fix(x) for k,x in v.items()}
  if isinstance(v,list):return [fix(x) for x in v]
  if isinstance(v,tuple):return tuple(fix(x) for x in v)
  if isinstance(v,str) and v.endswith('.npy'):
   if '/data/' in v:return str(ROOT/'data'/v.split('/data/',1)[1])
   if v.startswith('data/'):return str(ROOT/v)
  return v
 cfg=Config(fix(cfg.to_dict()));cfg.model.img_backbone.pretrained=None
 annotation=ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl';cfg.data.test.ann_file=str(annotation);cfg.data.test.data_root=str(ROOT/'data/nuscenes');cfg.data.test.work_dir=str(OUT)
 if 'eval_config' in cfg.data.test:cfg.data.test.eval_config.ann_file=str(annotation);cfg.data.test.eval_config.data_root=str(ROOT/'data/nuscenes')
 cfg.work_dir=str(OUT);cfg.dump(str(OUT/'runtime_config.py'))
 infos=sorted(load(annotation)['infos'],key=lambda i:i['timestamp']);scenes={}
 for j,i in enumerate(infos):scenes.setdefault(i['scene_token'],[]).append(j)
 workers=[[],[]];sizes=[0,0]
 for s in sorted(scenes,key=lambda s:infos[scenes[s][0]]['timestamp']):
  w=min(range(2),key=lambda k:sizes[k]);workers[w].append(s);sizes[w]+=len(scenes[s])
 checkpoints={'zeroshot':ROOT/'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth','planning_only':ROOT/'work_dirs/e2e_without_detection_and_prediction_gt/latest.pth','oel':ROOT/'work_dirs/oel_tr2.0_boston_8_2/latest.pth'}
 paths=list(checkpoints.values())+list(PATHS.values())+[annotation,ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py',ROOT/'projects/mmdet3d_plugin/models/motion/motion_planning_head.py',ROOT/'projects/mmdet3d_plugin/models/detection3d/decoder.py',ROOT/'projects/mmdet3d_plugin/models/motion/decoder.py',ROOT/'projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py',CASE/'analyze.py',OUT.parent/'agent_pair_metrics.csv']
 manifest={str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'sha256':sha(p)} for p in paths}
 p={'aggregation':'Primary agent-frame-pair-weighted mean; secondary equal-frame mean. Scene-cluster percentile bootstrap, 1000 replicates, seed=0. Report same-target paired OEL gains and win fractions, with all common-agent control and all predeclared K/threshold/subset outcomes.','primary_K':10,'sensitivity_K':[1,5,20],'K_values':[1,5,10,20],'primary_detection_score_threshold':.2,'diagnostic_detection_score_threshold':.05,'association':'Native top-300 detections with correctly aligned quality-adjusted scores; same-class, confidence-ordered greedy GT match, strict <2m, class-specific nuScenes ranges, num_lidar_pts>0. Same GT instance across frames.','primary_comparison':'Top-10 union among common valid GT agents: targets attended by at least one model and successfully GT-associated at t and t+1 in all three methods. Same GT agent pairs for every method.','secondary_comparisons':['Source-defined Top-K on common valid GT agents','Intersection of all three Top-K GT sets','Own Top-K on common valid GT agents (different subsets; descriptive only)','All common valid agents (rerun control)'],'selection':'Native last gnn ego-to-agent attention over the 50 confidence-preselected detection queries; exact torch.topk independently for each K. Not nearest-K and not detection-confidence Top-K.','metric':'L2 metres and mean-coordinate L1 between highest-motion-score first future point transformed (z=0) to next lidar frame and next-frame detection center. Also prediction-to-human-GT and detection-to-human-GT errors.','frame_protocol':'Same scene, 0.4<dt<0.6 sec, current frame has complete ego GT and original reliable three-method sample correspondence. All scene input frames are inferred chronologically with fixed independent scene batch slots.','entropy_gate':'Not applied to the primary geometric evaluation. Separate training-style diagnostic reports planning entropy >0.2 and raw next detection confidence >0.4, nearest-neighbor <2m with duplicate targets allowed.','training_style_limit':'Next-frame detections are from continuous eval-mode inference, not the detached copied training head. This is not exact training Evo Loss replay. A missing match is N/A and lowers coverage, never a zero residual.','ranking_policy':'Do not choose K, thresholds, frame/agent subsets, or loss transformations to make OEL rank best. Report all preregistered results including unfavorable/empty outcomes.','inference':'Common saved OEL architecture and test pipeline for all three strict checkpoints; native FP16 eval and no updates; same batch size/scene grouping for all methods. Raw per-query extraction before postprocessing preserves exact attention/query mapping.','checkpoints':{m:str(p) for m,p in checkpoints.items()},'annotation':str(annotation),'n_frames':len(infos),'n_scenes':len(scenes),'scene_indices':scenes,'worker_scenes':workers,'worker_frames':sizes,'input_manifest':manifest}
 assert p['n_frames']==3727 and p['n_scenes']==94
 (OUT/'protocol.json').write_text(json.dumps(p,indent=2));print(json.dumps({k:v for k,v in p.items() if k not in ['scene_indices','worker_scenes','input_manifest']},indent=2))
if __name__=='__main__':main()
