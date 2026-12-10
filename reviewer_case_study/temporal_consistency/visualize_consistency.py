#!/usr/bin/env python
"""Original native Visualizer context + a separate scientific consistency panel."""
import csv,gc,hashlib,inspect,json,os,pickle,sys
from pathlib import Path
from types import SimpleNamespace
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(CASE/'native_runtime/matplotlib_cache'))
import numpy as np
import torch
torch.set_num_threads(1)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from analyze import PATHS,load
import tools.visualization.visualize as native
METHODS=list(PATHS);NAMES=['Zero-shot','Planning + Map (Evo=0)','OEL-AD']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savecsv(name,rows):
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def main():
 figures_only='--figures-only' in sys.argv
 rows=list(csv.DictReader(open(OUT/'display_cases.csv')));tokens={r[k] for r in rows for k in ['sample_token','next_sample_token']}
 audits={(r['method'],r['sample_token']):r for r in csv.DictReader(open(CASE/'identity_audit.csv')) if r['status']=='unique_pose_fingerprint' and r['sample_token'] in tokens}
 sourcefiles=[ROOT/'tools/visualization'/n for n in ['visualize.py','bev_render.py','cam_render.py']];hashes={str(p):sha(p) for p in sourcefiles}
 inputs=OUT/'inputs';inputs.mkdir(exist_ok=True);figs=OUT/'figures';figs.mkdir(exist_ok=True)
 auditrows=[];rawstats=[]
 # Original full outputs retained for the selected adjacent frames.
 for method in ([] if figures_only else METHODS):
  cp=inputs/(method+'_aligned_cpu.pkl')
  if not cp.exists():
   print('Read original results',method,flush=True);raw=load(PATHS[method]);aligned=[None]*3727
   for t in tokens:aligned[int(audits[(method,t)]['gt_index'])]=raw[int(audits[(method,t)]['result_index'])]
   with open(cp,'wb') as f:pickle.dump(aligned,f,protocol=4)
   del raw,aligned;gc.collect()
  data=load(cp)
  for t in sorted(tokens):
   a=audits[(method,t)];r=data[int(a['gt_index'])]['img_bbox'];rawstats.append({'method':method,'sample_token':t,'raw_cls_max':float(r['cls_scores'].max()),'saved_raw_cls_count_gt_0p4':int((r['cls_scores']>.4).sum()),'quality_adjusted_max':float(r['scores_3d'].max()),'native_boxes_ge_0p3':int((r['scores_3d']>=.3).sum())})
   auditrows.append({'method':method,'sample_token':t,'source_result_index':a['result_index'],'dataset_index':a['gt_index']})
  del data
  os.chdir(CASE/'native_runtime')
  v=native.Visualizer(SimpleNamespace(config=str(CASE/'native_runtime/native_visualize_config.py'),result_path=str(cp),out_dir=str(OUT/'native'/method)),dict(native.plot_choices))
  assert Path(inspect.getsourcefile(type(v))).resolve()==ROOT/'tools/visualization/visualize.py'
  for t in sorted(tokens):
   gi=int(audits[(method,t)]['gt_index']);assert v.dataset.data_infos[gi]['token']==t
   print('Original Visualizer.add_vis',method,t,gi,flush=True);v.add_vis(gi)
  del v;gc.collect()
 if not figures_only:
  savecsv('native_frame_alignment.csv',auditrows);savecsv('raw_confidence_availability.csv',rawstats)
 saved=[]
 for row in rows:
  token=row['sample_token'];iid=row['instance_index'];threshold=float(row['threshold']);fig,axes=plt.subplots(2,3,figsize=(16,11))
  gt=np.array([float(row['next_gt_x']),float(row['next_gt_y'])]);points=[np.zeros(2)]
  for m in METHODS:
   points += [np.array([float(row[m+'_prediction_x']),float(row[m+'_prediction_y'])])-gt,np.array([float(row[m+'_next_detection_x']),float(row[m+'_next_detection_y'])])-gt]
  pts=np.array(points);pad=max(.6,float(np.ptp(pts,axis=0).max())*.15);xmin,ymin=pts.min(0)-pad;xmax,ymax=pts.max(0)+pad
  for col,(m,name) in enumerate(zip(METHODS,NAMES)):
   gi=int(audits[(m,token)]['gt_index']);p=OUT/'native'/m/'bev_pred'/('%04d.jpg'%gi)
   axes[0,col].imshow(Image.open(p));axes[0,col].axis('off');axes[0,col].set_title(name+' | Planning 3s L2 = %.3f m'%float(row[m+'_planning_L2']),fontsize=11)
   ax=axes[1,col];pred=np.array([float(row[m+'_prediction_x']),float(row[m+'_prediction_y'])])-gt;det=np.array([float(row[m+'_next_detection_x']),float(row[m+'_next_detection_y'])])-gt
   ax.plot([pred[0],det[0]],[pred[1],det[1]],c='#a224a1',lw=2.3)
   ax.plot([pred[0],0],[pred[1],0],c='#3274b5',ls=':',lw=1.7)
   ax.plot([det[0],0],[det[1],0],c='#d84b3e',ls=':',lw=1.7)
   ax.scatter(*pred,marker='^',s=120,c='#3274b5',zorder=5);ax.scatter(*det,marker='s',s=100,c='#d84b3e',zorder=5);ax.scatter(0,0,marker='*',s=220,c='black',zorder=6)
   text='Consistency L2: %.3f m\nPrediction to GT: %.3f m\nDetection to GT: %.3f m\nNext detection score: %.3f'%(float(row[m+'_consistency_L2']),float(row[m+'_prediction_to_GT']),float(row[m+'_next_detection_to_GT']),float(row[m+'_next_score']))
   ax.text(.02,1.02,text,transform=ax.transAxes,va='bottom',fontsize=9,bbox=dict(facecolor='white',alpha=.88,edgecolor='#dddddd'))
   ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),xlabel='Next-frame LiDAR x relative to GT (m)',ylabel='Next-frame LiDAR y relative to GT (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
  legend=[Line2D([],[],marker='^',color='#3274b5',ls='',label='Prediction made at t for t+0.5s'),Line2D([],[],marker='s',color='#d84b3e',ls='',label='Detection at next frame (pseudo reference)'),Line2D([],[],marker='*',color='black',ls='',label='Human GT at next frame'),Line2D([],[],color='#a224a1',lw=2,label='Temporal consistency residual')]
  fig.legend(handles=legend,loc='lower center',ncol=2,fontsize=10)
  label='PRIMARY protocol' if threshold==.2 else 'LOW-CONFIDENCE DIAGNOSTIC'
  fig.suptitle('%s | sample %s | GT agent #%s\nSame GT identity across all methods and both frames; score >= %.2f; dt = %.6f s'%(label,token,iid,threshold,float(row['dt_s'])),fontsize=11,y=.985)
  fig.text(.5,.065,'Top: original native BEV rendering (score >= 0.3). Bottom: separate diagnostic at the stated threshold.\nThe next-frame detection is a model pseudo reference, not ground truth. Exact training Evo loss is not replayed.',ha='center',fontsize=9)
  fig.subplots_adjust(top=.92,bottom=.14,hspace=.30,wspace=.2)
  stem=figs/(token+'_agent'+iid+'_score'+str(threshold));fig.savefig(str(stem)+'.png',dpi=160);fig.savefig(str(stem)+'.pdf');plt.close(fig)
  saved.append({'sample_token':token,'next_sample_token':row['next_sample_token'],'instance_index':iid,'threshold':threshold,'png':str(stem)+'.png','pdf':str(stem)+'.pdf'})
 for p,h in hashes.items():assert sha(p)==h
 (OUT/'figure_manifest.json').write_text(json.dumps({'figures':saved,'native_source_sha256_unchanged':hashes,'native_frames':len(tokens)*3,'native_images':len(tokens)*3*4},indent=2));print('DONE figures',len(saved),'native frame-method pairs',len(tokens)*3,flush=True)
if __name__=='__main__':main()
