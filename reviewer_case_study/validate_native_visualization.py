#!/usr/bin/env python
"""Validate outputs from the original Visualizer without altering its rendering."""
import csv,hashlib,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from analyze import OUT,ROOT,load,PATHS

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 d=OUT/'native_visualizations';m=json.loads((d/'native_manifest.json').read_text());a=list(csv.DictReader(open(d/'native_alignment.csv')))
 assert m['all_24_combine_images_exist'];assert len(a)==24;assert len(m['comparisons'])==8
 assert m['entrypoint']==str(ROOT/'tools/visualization/visualize.py')
 assert all(m['plot_choices'][k] for k in ['draw_pred','det','track','motion','map','planning'])
 for p,digest in m['source_sha256_unchanged'].items():assert sha(Path(p))==digest
 for r in m['resource_provenance']:assert sha(Path(r['source']))==sha(Path(r['runtime_copy']))==r['sha256']
 trace=json.loads((d/'native_call_trace.json').read_text())
 from collections import Counter
 counts=Counter((str(Path(r['file']).relative_to(ROOT)),r['function']) for r in trace)
 for p,fun in [('tools/visualization/visualize.py','add_vis'),('tools/visualization/visualize.py','combine'),('tools/visualization/bev_render.py','render'),('tools/visualization/cam_render.py','render')]:assert counts[(p,fun)]>=24
 images=[];gt_hashes={}
 for r in a:
  method=r['method'];index=int(r['dataset_index']);base=d/method;name='%04d.jpg'%index
  sizes={}
  for kind in ['bev_gt','bev_pred','cam_pred','combine']:
   p=base/kind/name
   with Image.open(p) as im:sizes[kind]=im.size;im.verify()
   images.append(str(p))
  assert sizes['combine'][0]==sum(sizes[k][0] for k in ['cam_pred','bev_pred','bev_gt'])
  assert len({s[1] for s in sizes.values()})==1
  token=r['sample_token'];gt_hashes.setdefault(token,set()).add(sha(base/'bev_gt'/name))
 assert all(len(s)==1 for s in gt_hashes.values()),'GT native image differs between models'
 for c in m['comparisons']:
  with Image.open(c['jpg']) as im:im.verify()
  assert Path(c['pdf']).read_bytes().startswith(b'%PDF')
 # Every preserved original query / mode used by native is consistent with the
 # earlier independently extracted analysis data, including low-score queries.
 verified_predictions=0
 for method in PATHS:
  compact=load(OUT/(method+'_compact_v3.pkl'))['samples'];raw=load(OUT/'native_runtime'/(method+'_native_results_cpu.pkl'))
  for r in a:
   if r['method']!=method:continue
   t=r['sample_token'];x=raw[int(r['dataset_index'])]['img_bbox'];c=compact[t]
   mask=x['scores_3d'].numpy()>=.05
   assert x['boxes_3d'].shape[0]==300
   for k in ['boxes_3d','scores_3d','labels_3d','trajs_3d','trajs_score','instance_ids']:assert np.array_equal(x[k].numpy()[mask],c[k]),(method,t,k)
   for k in ['planning','planning_score','final_planning']:assert np.array_equal(x[k].numpy(),c[k]),(method,t,k)
   verified_predictions+=1
 videos=[]
 for method in PATHS:
  p=d/method/'video.mp4';cap=cv2.VideoCapture(str(p));ok,frame=cap.read();assert cap.isOpened() and ok
  videos.append({'path':str(p),'frames':int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),'fps':cap.get(cv2.CAP_PROP_FPS)});cap.release()
 result={'status':'passed','native_image_files_verified':len(images),'three_model_comparisons':8,'preserved_prediction_entries_verified':verified_predictions,'gt_identical_across_three_methods':True,'original_source_sha256_unchanged':True,'resources_byte_identical_to_existing_workspace_assets':True,'native_method_call_counts':{'%s:%s'%k:v for k,v in counts.items()},'videos':videos}
 (d/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
