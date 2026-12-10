#!/usr/bin/env python
"""Reproducible provenance and split audit. Reads only original experiment files."""
import ast, collections, hashlib, json, os, subprocess
from pathlib import Path
from analyze import ROOT,OUT,PATHS,load
import torch

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def file_record(p):
 st=p.stat();return {'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':digest(p)}
def audit():
 droot=ROOT/'data/nuscenes/v1.0-trainval'
 tables={n:{x['token']:x for x in json.loads((droot/(n+'.json')).read_text())} for n in ['sample','scene','log']}
 split={};sets={}
 for label,path in [('source_train','custom_split_v2/nuscenes_boston_sg_split_infos_train.pkl'),('source_validation','custom_split_v2/nuscenes_boston_sg_split_infos_val.pkl'),('boston_train','custom_split_boston/nuscenes_boston_infos_train.pkl'),('boston_validation','custom_split_boston/nuscenes_boston_infos_val.pkl')]:
  data=load(ROOT/'data/infos'/path);infos=data['infos'];tokens={i['token'] for i in infos};sets[label]=tokens;scenes={i['scene_token'] for i in infos};errors=[]
  for i in infos:
   s=tables['sample'].get(i['token']);scene=tables['scene'][i['scene_token']]
   if not s or s['scene_token']!=i['scene_token'] or s['timestamp']!=i['timestamp'] or tables['log'][scene['log_token']]['location']!=i['map_location']:errors.append(i['token'])
  complete={s['token'] for s in tables['sample'].values() if s['scene_token'] in scenes}
  split[label]={'path':str(ROOT/'data/infos'/path),'samples':len(infos),'unique_tokens':len(tokens),'scenes':len(scenes),'locations':dict(collections.Counter(i['map_location'] for i in infos)),'metadata_errors':errors,'complete_scenes':tokens==complete,'metadata':data['metadata']}
  print(label,split[label]['samples'],split[label]['locations'],flush=True)
  del data,infos
 split['overlaps']={a+'__'+b:len(sets[a]&sets[b]) for a,b in [('source_train','boston_validation'),('boston_train','boston_validation'),('source_validation','boston_validation')]}
 (OUT/'dataset_audit.json').write_text(json.dumps(split,indent=2))
 # Embedded checkpoint configs establish training provenance independently of directory names.
 meta={};fingerprints={}
 checkpoints={'source':ROOT/'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth','planning_only':ROOT/'work_dirs/e2e_without_detection_and_prediction_gt/latest.pth','oel':ROOT/'work_dirs/oel_tr2.0_boston_8_2/latest.pth'}
 for label,p in checkpoints.items():
  obj=torch.load(p,map_location='cpu');m=obj.get('meta',{});meta[label]=m
  fingerprints[label]={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in obj['state_dict'].items()}
  del obj
 changes={}
 for label in ['planning_only','oel']:
  bygroup={}
  for k,v in fingerprints[label].items():
   group='.'.join(k.split('.')[:2])
   bygroup.setdefault(group,{'total':0,'changed_from_source':0});bygroup[group]['total']+=1;bygroup[group]['changed_from_source']+=int(fingerprints['source'].get(k)!=v)
  changes[label]=bygroup
 (OUT/'checkpoint_metadata.json').write_text(json.dumps(meta,indent=2,default=str))
 (OUT/'checkpoint_parameter_changes.json').write_text(json.dumps(changes,indent=2))
 # The actual logged losses are stronger evidence than present-day code comments.
 losses={}
 for label,sub in [('planning_only','e2e_without_detection_and_prediction_gt'),('oel','oel_tr2.0_boston_8_2')]:
  p=next((ROOT/'work_dirs'/sub).glob('*.log.json'));rows=[json.loads(line) for line in p.read_text().splitlines() if line.strip()];train=[r for r in rows if r.get('mode')=='train'];keys=sorted({k for r in train for k in r if 'loss' in k})
  losses[label]={'log':str(p),'training_records':len(train),'loss_keys':keys,'loss_ranges':{k:[min(r[k] for r in train if k in r),max(r[k] for r in train if k in r)] for k in keys}}
 (OUT/'training_loss_audit.json').write_text(json.dumps(losses,indent=2))
 files=list(PATHS.values())+[ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl']+list(checkpoints.values())
 files += [ROOT/p for p in ['projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py','projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py','projects/mmdet3d_plugin/datasets/evaluation/motion/motion_utils.py','projects/mmdet3d_plugin/models/motion/decoder.py','projects/mmdet3d_plugin/models/motion/instance_queue.py','projects/mmdet3d_plugin/models/detection3d/detection3d_blocks.py','tools/visualization/bev_render.py','tools/visualization/cam_render.py','projects/configs/sparsedrive_small_stage2.py','projects/configs/sparsedrive_small_stage2_zeroshot_rescore_fixed.py','scripts/test_singapore_stage2_zeroshot.sh']]
 records=[file_record(p) for p in files]
 (OUT/'input_manifest.json').write_text(json.dumps(records,indent=2))
 (OUT/'git_status_at_audit.txt').write_text(subprocess.check_output(['git','-C',str(ROOT),'status','--short'],text=True))
 print('AUDIT DONE',flush=True)
if __name__=='__main__':audit()
