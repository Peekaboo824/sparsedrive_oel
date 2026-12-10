#!/usr/bin/env python
"""Run the actual tools/visualization/visualize.py Visualizer, unchanged.
Only data preparation (CPU pickle, explicit audited frame alignment, local paths)
and selection of eight indices are handled here. All native rendering methods
and plot_choices remain untouched. No project-source writes or monkeypatching.
"""
import argparse
import copy
import csv
import gc
import hashlib
import inspect
import json
import os
import pickle
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
CASE = Path(__file__).resolve().parent
ROOT = CASE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(CASE))
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR',str(CASE/'native_runtime/matplotlib_cache'))
from analyze import PATHS,load
import numpy as np
import torch
torch.set_num_threads(1)
from mmcv import Config
# Actual source modules, not AST-extracted functions or substitute renderers.
import tools.visualization.visualize as native
from PIL import Image,ImageDraw,ImageFont

RUNTIME=CASE/'native_runtime'
DEST=CASE/'native_visualizations'
SOURCE_CONFIG=ROOT/'work_dirs/oel_tr2.0_boston_8_2/sparsedrive_small_stage2.py'
ANNOTATION=ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl'
METHOD_NAMES={'zeroshot':'Zero-shot','planning_only':'Planning + Map adaptation (Evo=0)','oel':'OEL-AD'}

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def readcsv(p):return list(csv.DictReader(open(p)))
def native_sources():
 return [ROOT/p for p in ['tools/visualization/visualize.py','tools/visualization/bev_render.py','tools/visualization/cam_render.py','projects/mmdet3d_plugin/datasets/nuscenes_3d_dataset.py','projects/mmdet3d_plugin/datasets/utils.py']]

def prepare():
 RUNTIME.mkdir(exist_ok=True);DEST.mkdir(exist_ok=True)
 resources=RUNTIME/'resources';resources.mkdir(exist_ok=True)
 resource_records=[]
 for filename in ['sdc_car.png','legend.png']:
  candidates=[ROOT/'resources'/filename,ROOT.parent/'SparseDrive/resources'/filename]
  source=next((p for p in candidates if p.is_file()),None)
  if source is None:raise FileNotFoundError('Original visualization resource not available: '+filename)
  target=resources/filename;shutil.copyfile(source,target)
  assert sha(source)==sha(target)
  resource_records.append({'source':str(source),'runtime_copy':str(target),'sha256':sha(source)})
 selected=sorted(readcsv(CASE/'recommended_cases.csv'),key=lambda r:int(r['gallery_order']))
 wanted={r['sample_token'] for r in selected}
 audits=[r for r in readcsv(CASE/'identity_audit.csv') if r['status']=='unique_pose_fingerprint' and r['sample_token'] in wanted]
 lookup={(r['method'],r['sample_token']):r for r in audits}
 source=load(ANNOTATION);infos=sorted(source['infos'],key=lambda i:i['timestamp'])
 # Preserve all validation frames, order and GT. get_ann_info reads future rows.
 # Change only file paths in an independent annotation copy.
 for i in infos:
  for cam in i['cams'].values():
   p=Path(cam['data_path'])
   if not p.is_file():p=ROOT/'data/nuscenes'/cam['data_path'].split('data/nuscenes/')[-1]
   assert p.is_file(),str(p)
   cam['data_path']=str(p.resolve())
  lp=i['lidar_path'];i['lidar_path']=str((ROOT/'data/nuscenes'/lp.split('data/nuscenes/')[-1]).resolve())
 local_annotation=RUNTIME/'boston_val_absolute_paths.pkl'
 with open(local_annotation,'wb') as f:pickle.dump({'infos':infos,'metadata':source['metadata']},f,protocol=4)
 val=copy.deepcopy(Config.fromfile(str(SOURCE_CONFIG)).data.val)
 val.ann_file=str(local_annotation);val.data_root=str((ROOT/'data/nuscenes').resolve())
 if val.get('eval_config'):
  val.eval_config.ann_file=str(local_annotation);val.eval_config.data_root=val.data_root
 config_path=RUNTIME/'native_visualize_config.py';Config(dict(data=dict(val=val))).dump(str(config_path))
 alignment=[]
 for m in PATHS:
  for row in selected:
   token=row['sample_token'];a=lookup[(m,token)];gi=int(a['gt_index'])
   assert infos[gi]['token']==token
   alignment.append({'method':m,'sample_token':token,'scene_token':row['scene_token'],'source_result_index':int(a['result_index']),'dataset_index':gi,'output_image':str(DEST/m/'combine'/('%04d.jpg'%gi))})
 with open(DEST/'native_alignment.csv','w') as f:
  w=csv.DictWriter(f,alignment[0].keys());w.writeheader();w.writerows(alignment)
 return selected,lookup,infos,config_path,resource_records,alignment

def prepare_results(method,lookup,selected,infos):
 path=RUNTIME/(method+'_native_results_cpu.pkl')
 signature={'result_path':str(PATHS[method]),'result_bytes':PATHS[method].stat().st_size,'result_mtime_ns':PATHS[method].stat().st_mtime_ns,'selected':[(row['sample_token'],int(lookup[(method,row['sample_token'])]['result_index']),int(lookup[(method,row['sample_token'])]['gt_index'])) for row in selected]}
 sigpath=RUNTIME/(method+'_input_signature.json')
 signature=json.loads(json.dumps(signature))
 if path.exists() and sigpath.exists() and json.loads(sigpath.read_text())==signature:return path
 print('Read original full results -> CPU:',method,flush=True)
 raw=load(PATHS[method]);aligned=[None]*len(infos)
 for row in selected:
  a=lookup[(method,row['sample_token'])];ri=int(a['result_index']);gi=int(a['gt_index'])
  # Keep original complete result entries: 300 queries, all modes, scores,
  # map vectors, history, ego anchors. No confidence filtering/trajectory edits.
  aligned[gi]=raw[ri]
 with open(path,'wb') as f:pickle.dump(aligned,f,protocol=4)
 sigpath.write_text(json.dumps(signature,indent=2))
 del raw,aligned;gc.collect()
 return path

def comparisons(selected,alignment):
 by={(a['method'],a['sample_token']):a for a in alignment};d=DEST/'comparisons';d.mkdir(exist_ok=True)
 output=[]
 try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',48)
 except OSError:font=ImageFont.load_default()
 for row in selected:
  token=row['sample_token'];ims=[]
  for method in PATHS:
   p=Path(by[(method,token)]['output_image'])
   with Image.open(p) as im:ims.append(im.convert('RGB'))
  assert len({im.size for im in ims})==1
  w,h=ims[0].size;margin=90;canvas=Image.new('RGB',(w,(h+margin)*len(ims)),'white');draw=ImageDraw.Draw(canvas)
  for k,(method,im) in enumerate(zip(PATHS,ims)):
   text=METHOD_NAMES[method]+' | '+token+' | native Visualizer output'
   draw.text((30,k*(h+margin)+15),text,fill='black',font=font);canvas.paste(im,(0,k*(h+margin)+margin))
  path=d/(token+'.jpg');canvas.save(path,quality=95)
  # Original pixels only; added labels are outside each native output.
  canvas.save(d/(token+'.pdf'),'PDF',resolution=150)
  output.append({'sample_token':token,'jpg':str(path),'pdf':str(d/(token+'.pdf')),'width':canvas.width,'height':canvas.height})
 return output

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--methods',nargs='+',choices=list(PATHS),default=list(PATHS));parser.add_argument('--limit',type=int);parser.add_argument('--no-video',action='store_true');args=parser.parse_args()
 sources={str(p):sha(p) for p in native_sources()}
 selected,lookup,infos,config,resources,alignment=prepare()
 if args.limit:selected=selected[:args.limit]
 calls=[];names={'__init__','add_vis','combine','render','draw_detection_gt','draw_detection_pred','draw_track_pred','draw_motion_gt','draw_motion_pred','draw_map_gt','draw_map_pred','draw_planning_gt','draw_planning_pred','image2video'}
 def profile(frame,event,arg):
  if event!='call':return
  path=frame.f_code.co_filename;name=frame.f_code.co_name
  if path in sources and name in names:
   calls.append({'file':path,'function':name,'line':frame.f_code.co_firstlineno})
 for method in args.methods:
  cpu_path=prepare_results(method,lookup,selected,infos)
  print('Construct original Visualizer:',method,flush=True)
  os.chdir(RUNTIME)
  sys.setprofile(profile)
  visualizer=native.Visualizer(SimpleNamespace(config=str(config),result_path=str(cpu_path),out_dir=str(DEST/method)),dict(native.plot_choices))
  assert Path(inspect.getsourcefile(type(visualizer))).resolve()==ROOT/'tools/visualization/visualize.py'
  for row in selected:
   gi=int(lookup[(method,row['sample_token'])]['gt_index'])
   assert visualizer.dataset.data_infos[gi]['token']==row['sample_token']
   assert visualizer.results[gi] is not None
   print('NATIVE add_vis',method,row['sample_token'],gi,flush=True)
   visualizer.add_vis(gi)
  if not args.no_video:visualizer.image2video()
  sys.setprofile(None)
  del visualizer;gc.collect()
 for p,digest in sources.items():assert sha(p)==digest,'Original source modified: '+p
 # Keep a real call trace, proving the original methods actually executed.
 tracepath=DEST/'native_call_trace.json'
 previous=json.loads(tracepath.read_text()) if tracepath.exists() else []
 tracepath.write_text(json.dumps(previous+calls,indent=2))
 completed=all((DEST/a['method']/'combine'/('%04d.jpg'%a['dataset_index'])).is_file() for a in alignment)
 combined=comparisons(selected,alignment) if completed and len(selected)==8 else []
 manifest={'entrypoint':str(ROOT/'tools/visualization/visualize.py'),'execution':'Imported original module and directly executed unchanged Visualizer.__init__, add_vis, BEVRender.render, CamRender.render, combine, image2video','plot_choices':native.plot_choices,'detection_score_threshold':0.3,'bev_motion_top_k':3,'bev_planning_top_k':3,'bev_limits_m':[-40,40,-40,40],'camera_planning':'final_planning','bev_planning':'GT-command-specific top-3 planning modes, original implementation','bev_agent_horizon_seconds':6,'ego_horizon_seconds':3,'resource_provenance':resources,'source_sha256_unchanged':sources,'all_24_combine_images_exist':completed,'comparisons':combined}
 (DEST/'native_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('DONE ORIGINAL VISUALIZER',len(calls),'source-method calls;',len(combined),'three-model comparisons',flush=True)
if __name__=='__main__':main()
