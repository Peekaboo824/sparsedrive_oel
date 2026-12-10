#!/usr/bin/env python
"""Audit source city/split and prepare independent source-domain inference."""
import json,sys,collections,hashlib,shutil
from pathlib import Path
from mmcv import Config
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent;CASE=SCENARIO.parent;ROOT=CASE.parent
sys.path.insert(0,str(CASE));from analyze import load


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()


def main():
 metadata=json.loads((CASE/'checkpoint_metadata.json').read_text());source=Config.fromstring(metadata['source']['config'],'.py')
 annotation=ROOT/'data/infos/custom_split_v2/nuscenes_boston_sg_split_infos_train.pkl';x=load(annotation);infos=sorted(x['infos'],key=lambda i:i['timestamp'])
 scenes=collections.defaultdict(list)
 for j,i in enumerate(infos):scenes[i['scene_token']].append(j);assert i['map_location'].startswith('singapore-')
 nusc=ROOT/'data/nuscenes/v1.0-trainval';logs={r['token']:r for r in json.loads((nusc/'log.json').read_text())};meta_scenes=json.loads((nusc/'scene.json').read_text())
 singapore={r['token'] for r in meta_scenes if logs[r['log_token']]['location'].startswith('singapore-')}
 assert set(scenes)==singapore,'Source training annotations do not cover all available Singapore scenes; re-audit heldout possibility.'
 cfg=Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_zeroshot_rescore_fixed.py'))
 # Only local paths/workdir change; inference decoder matches the existing Zero-shot deployment.
 def fix(v):
  if isinstance(v,dict):return {k:fix(a) for k,a in v.items()}
  if isinstance(v,list):return [fix(a) for a in v]
  if isinstance(v,tuple):return tuple(fix(a) for a in v)
  if isinstance(v,str) and v.endswith('.npy'):
   if '/data/' in v:return str(ROOT/'data'/v.split('/data/',1)[1])
   if v.startswith('data/'):return str(ROOT/v)
  return v
 cfg=Config(fix(cfg.to_dict()));cfg.model.img_backbone.pretrained=None
 cfg.data.test.ann_file=str(annotation);cfg.data.test.data_root=str(ROOT/'data/nuscenes');cfg.data.test.work_dir=str(OUT)
 cfg.data.test.eval_config.ann_file=str(annotation);cfg.data.test.eval_config.data_root=str(ROOT/'data/nuscenes')
 cfg.work_dir=str(OUT);cfg.dump(str(OUT/'source_runtime_config.py'))
 checkpoint=ROOT/'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth'
 # Native code hashes pin inference, classification and metric implementations.
 paths=[checkpoint,annotation,ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py',ROOT/'projects/mmdet3d_plugin/models/motion/decoder.py',ROOT/'projects/mmdet3d_plugin/models/motion/motion_planning_head.py',ROOT/'projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py',SCENARIO/'road_geometry.py',SCENARIO/'per_frame_planning.csv']
 audit={str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'sha256':sha(p)} for p in paths}
 ordered=sorted(scenes,key=lambda t:infos[scenes[t][0]]['timestamp']);workers=[[],[]];sizes=[0,0]
 for token in ordered:
  worker=min(range(2),key=lambda k:sizes[k]);workers[worker].append(token);sizes[worker]+=len(scenes[token])
 plan={'annotation':str(annotation),'checkpoint':str(checkpoint),'n_frames':len(infos),'n_scenes':len(scenes),
       'location_counts':dict(collections.Counter(i['map_location'] for i in infos)),
       'n_full_future_GT_frames':sum(bool(i['gt_ego_fut_masks'].all()) for i in infos),
       'source_checkpoint_training_annotation_in_metadata':source.data.train.ann_file,
       'source_checkpoint_validation_annotation_in_metadata':source.data.val.ann_file,
       'all_available_Singapore_scene_count':len(singapore),'heldout_source_scene_count':len(singapore-set(scenes)),
       'evaluation_role':'Source-domain TRAINING-SCENE reference; the checkpoint has trained on these Singapore scenes. Not independent source validation or a fair heldout cross-domain generalization estimate.',
       'explicit_user_choice':'User authorized evaluation on existing source data with training-scene-reference label.',
       'decoder':'Same source checkpoint and corrected collision rescore as existing Zero-shot Boston result: use_rescore=True, correct_ego_box_offset=True.',
       'target_limit':'Existing Planning-only/OEL Boston results retain legacy correct_ego_box_offset=False. Existing target predictions are not changed.',
       'city_comparison':'Singapore and Boston use different scenes, not paired samples. Road composition and train-seen reference affect comparisons.',
       'scene_indices':dict(scenes),'worker_scenes':workers,'worker_frame_counts':sizes,'input_manifest':audit}
 (OUT/'evaluation_plan.json').write_text(json.dumps(plan,indent=2))
 for suffix in ['png','pdf']:
  src=SCENARIO/'figures'/('experiment1_planning.'+suffix);dest=OUT/('previous_experiment1_planning.'+suffix)
  if src.exists() and not dest.exists():shutil.copy2(src,dest)
 print(json.dumps({k:v for k,v in plan.items() if k not in ['scene_indices','worker_scenes','input_manifest']},indent=2),flush=True)


if __name__=='__main__':main()
