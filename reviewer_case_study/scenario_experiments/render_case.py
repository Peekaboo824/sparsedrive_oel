#!/usr/bin/env python
"""Experiment 3: original native Visualizer context + quantitative GT overlays."""
import csv,gc,hashlib,inspect,json,os,pickle,shutil,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
torch.set_num_threads(1);os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(CASE/'native_runtime/matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from analyze import load,pose,match,PATHS
from verify_gt import iter_array
import tools.visualization.visualize as native
from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
METHODS=list(PATHS);NAMES=['Zero-shot','Planning-only','OEL-AD']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def npdict(x):return {k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in x.items()}
def box(ax,b,c,ls='-'):
 p=box3d_to_corners(np.array(b)[None])[:,[0,3,7,4,0],:2][0];ax.plot(p[:,0],p[:,1],c=c,ls=ls,lw=1.2)
def line(ax,p,c,ls='-',lw=2):ax.plot(p[:,0],p[:,1],color=c,ls=ls,lw=lw,marker='o',ms=2)
def main():
 row=json.loads((OUT/'representative_case.json').read_text())
 if row is None:raise RuntimeError('No real case passes the stated criteria.')
 t=row['sample_token'];nt=row['next_sample_token'];threshold=float(row['threshold']);d=OUT/'case_study'/t;d.mkdir(parents=True,exist_ok=True);inputs=d/'inputs';inputs.mkdir(exist_ok=True)
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp']);by={i['token']:(j,i) for j,i in enumerate(infos)};j,i=by[t];nj,n=by[nt];iid=int(row['instance_index']);gi=int(row['gt_index']);ng=int(row['next_gt_index']);assert i['instance_inds'][gi]==n['instance_inds'][ng]==iid
 audits={(r['method'],r['sample_token']):r for r in csv.DictReader(open(CASE/'identity_audit.csv')) if r['status']=='unique_pose_fingerprint' and r['sample_token'] in [t,nt]}
 sourcefiles=[ROOT/'tools/visualization'/p for p in ['visualize.py','bev_render.py','cam_render.py']];hashes={str(p):sha(p) for p in sourcefiles}
 models={};align=[]
 for m in METHODS:
  cp=inputs/(m+'_aligned_cpu.pkl')
  if not cp.exists():
   print('Loading full original results',m,flush=True);raw=load(PATHS[m]);subset=[None]*len(infos)
   for token in [t,nt]:
    a=audits[(m,token)];subset[int(a['gt_index'])]=raw[int(a['result_index'])]
   with open(cp,'wb') as f:pickle.dump(subset,f,protocol=4)
   del raw,subset;gc.collect()
  cpu=load(cp);models[m]=(npdict(cpu[j]['img_bbox']),npdict(cpu[nj]['img_bbox']))
  reuse='--reuse-native' in sys.argv
  if reuse:
   previous=json.loads((d/'case_metadata.json').read_text());assert previous['native_source_sha256_unchanged']==hashes
   for token in [t,nt]:
    idx=by[token][0]
    for kind in ['bev_gt','bev_pred','cam_pred','combine']:assert (d/'native'/m/kind/('%04d.jpg'%idx)).is_file()
    align.append({'method':m,'sample_token':token,'source_result_index':audits[(m,token)]['result_index'],'dataset_index':idx})
   del cpu;gc.collect()
  else:
   os.chdir(CASE/'native_runtime');v=native.Visualizer(SimpleNamespace(config=str(CASE/'native_runtime/native_visualize_config.py'),result_path=str(cp),out_dir=str(d/'native'/m)),dict(native.plot_choices))
   assert Path(inspect.getsourcefile(type(v))).resolve()==ROOT/'tools/visualization/visualize.py'
   for token in [t,nt]:
    idx=by[token][0];assert v.dataset.data_infos[idx]['token']==token;v.add_vis(idx);align.append({'method':m,'sample_token':token,'source_result_index':audits[(m,token)]['result_index'],'dataset_index':idx})
   del v,cpu;gc.collect()
   print('Native rendered',m,flush=True)
 T=np.linalg.inv(pose(n))@pose(i);gtplan=np.r_[np.zeros((1,2)),i['gt_ego_fut_trajs'].cumsum(0)];mask=i['gt_agent_fut_masks'][gi,:6].astype(bool);gtmotion=i['gt_agent_fut_trajs'][gi,:6].cumsum(0)+i['gt_boxes'][gi,:2];gtmotionplot=np.r_[i['gt_boxes'][gi:gi+1,:2],gtmotion[mask]];gtnext=n['gt_boxes'][ng,:2]
 details=[];points=[gtplan,gtmotionplot];tri=[np.zeros(2)]
 for m in METHODS:
  a,b=models[m];_,cm,_=match(i,a,threshold);_,nm,_=match(n,b,threshold);pi=cm[gi][0];ni=nm[ng][0];mode=int(a['trajs_score'][pi].argmax());motion=a['trajs_3d'][pi,mode,:6];p=(T@np.r_[motion[0],0,1])[:2];det=b['boxes_3d'][ni,:2];err=np.linalg.norm(motion[mask]-gtmotion[mask],axis=-1)
  r={'method':m,'sample_token':t,'next_sample_token':nt,'GT_instance_index':iid,'class':str(i['gt_names'][gi]),'threshold':threshold,'valid_agent_future_points':int(mask.sum()),'Planning_Avg_L2_m':float(row[m+'_planning_Avg_L2_m']),'Planning_Avg_Collision_pct':float(row[m+'_planning_Avg_Collision_pct']),'Planning_L2_3s_m':float(row[m+'_planning_L2_3s']),'Planning_collision_3s_pct':float(row[m+'_collision_3s_pct']),'Consistency_L2_m':float(np.linalg.norm(p-det)),'Prediction_to_next_GT_m':float(np.linalg.norm(p-gtnext)),'Next_detection_to_GT_m':float(np.linalg.norm(det-gtnext)),'Agent_ADE_3s_m':float(err.mean()),'Agent_FDE_3s_m':float(err[-1]),'current_detection_score':float(a['scores_3d'][pi]),'next_detection_score':float(b['scores_3d'][ni])}
  assert abs(r['Consistency_L2_m']-float(row[m+'_consistency_L2']))<1e-6
  r.update(pi=pi,ni=ni,mode=mode);details.append(r);points.extend([np.r_[np.zeros((1,2)),a['final_planning']],np.r_[a['boxes_3d'][pi:pi+1,:2],motion]]);tri.extend([p-gtnext,det-gtnext])
 allpts=np.concatenate(points);lim=max(12,float(np.abs(allpts).max())+3);tri=np.array(tri);span=max(1,float(np.ptp(tri,axis=0).max()));lo=tri.min(0)-.2*span;hi=tri.max(0)+.2*span
 fig,axes=plt.subplots(3,3,figsize=(17,17))
 for col,(m,name,r) in enumerate(zip(METHODS,NAMES,details)):
  a,b=models[m];axes[0,col].imshow(Image.open(d/'native'/m/'bev_pred'/('%04d.jpg'%j)));axes[0,col].axis('off');axes[0,col].set_title(name+' | native BEV at t',fontsize=12)
  ax=axes[1,col];line(ax,gtplan,'#238b45',lw=2.7);line(ax,np.r_[np.zeros((1,2)),a['final_planning']],'#ee7f1e',lw=2.5);line(ax,gtmotionplot,'#222222','--');line(ax,np.r_[a['boxes_3d'][r['pi']:r['pi']+1,:2],a['trajs_3d'][r['pi'],r['mode'],:6]],'#9633a6');box(ax,i['gt_boxes'][gi],'#222222','--');box(ax,a['boxes_3d'][r['pi']],'#9633a6');ax.scatter(0,0,c='black',marker='x')
  ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel='Current LiDAR x (m)',ylabel='Current LiDAR y (m)');ax.set_aspect('equal');ax.grid(alpha=.2);ax.set_title('Avg Planning L2 %.3f m | Agent ADE/FDE %.2f / %.2f m'%(r['Planning_Avg_L2_m'],r['Agent_ADE_3s_m'],r['Agent_FDE_3s_m']),fontsize=10)
  ax=axes[2,col];p=np.array([float(row[m+'_prediction_x']),float(row[m+'_prediction_y'])])-gtnext;det=np.array([float(row[m+'_next_detection_x']),float(row[m+'_next_detection_y'])])-gtnext
  ax.plot([p[0],det[0]],[p[1],det[1]],color='#9633a6',lw=2);ax.scatter(*p,c='#2878b5',marker='^',s=100);ax.scatter(*det,c='#d8493b',marker='s',s=90);ax.scatter(0,0,c='black',marker='*',s=180)
  ax.plot([0,p[0]],[0,p[1]],c='#2878b5',ls=':',lw=1);ax.plot([0,det[0]],[0,det[1]],c='#d8493b',ls=':',lw=1)
  ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Next LiDAR x relative to GT (m)',ylabel='Next LiDAR y relative to GT (m)');ax.set_aspect('equal');ax.grid(alpha=.2)
  ax.set_title('Consistency %.3f m | Prediction/Detection to GT %.2f / %.2f m\nNext detection score %.3f'%(r['Consistency_L2_m'],r['Prediction_to_next_GT_m'],r['Next_detection_to_GT_m'],r['next_detection_score']),fontsize=9)
 handles=[Line2D([],[],c='#238b45',label='Ego GT'),Line2D([],[],c='#ee7f1e',label='Ego final planning'),Line2D([],[],c='#222222',ls='--',label='Key agent GT'),Line2D([],[],c='#9633a6',label='Key agent top-1 prediction'),Line2D([],[],c='#2878b5',marker='^',ls='',label='Predicted next position'),Line2D([],[],c='#d8493b',marker='s',ls='',label='Next-frame detection (pseudo reference)'),Line2D([],[],c='black',marker='*',ls='',label='Human GT next position')]
 fig.legend(handles=handles,loc='lower center',ncol=4,fontsize=9);fig.suptitle('%s | %s | GT agent #%s (%s)\nLOW-CONFIDENCE DIAGNOSTIC: same GT identity across methods/frames; matching score >= %.2f'%(row['scenario'],t,iid,i['gt_names'][gi],threshold),fontsize=12,y=.985)
 fig.text(.5,.065,'Top row: unchanged original Visualizer (score >= 0.3). Other rows: quantitative diagnostics from real outputs and GT.\nAvg Planning = mean of cumulative 1s / 2s / 3s L2. Agent ADE/FDE use 3s. Next-frame detection is a model output, not human GT.',ha='center',fontsize=9)
 fig.subplots_adjust(top=.94,bottom=.12,hspace=.30,wspace=.22);fig.savefig(d/'representative_case.png',dpi=160);fig.savefig(d/'representative_case.pdf');plt.close(fig)
 for label,inf in [('current',i),('next',n)]:
  rel=inf['cams']['CAM_FRONT']['data_path'];path=Path(rel)
  if not path.is_file():path=ROOT/'data/nuscenes'/rel.split('data/nuscenes/')[-1]
  shutil.copyfile(path,d/('front_camera_'+label+'.jpg'))
 # Verify selected GT agent against original nuScenes human annotations.
 metadata=ROOT/'data/nuscenes/v1.0-trainval';instances=json.loads((metadata/'instance.json').read_text());instance_token=instances[iid]['token'];sequence=infos[j:j+7];wanted={x['token'] for x in sequence};anns={}
 for a in iter_array(metadata/'sample_annotation.json'):
  if a['sample_token'] in wanted and a['instance_token']==instance_token:anns[a['sample_token']]=a
 inv=np.linalg.inv(pose(i));checks=[]
 for k,inf in enumerate(sequence):
  if inf['token'] not in anns:continue
  p=(inv@np.r_[anns[inf['token']]['translation'],1])[:2];expected=i['gt_boxes'][gi,:2] if k==0 else gtmotion[k-1];checks.append({'sample_token':inf['token'],'step':k,'converter_GT_vs_manual_error_m':float(np.linalg.norm(p-expected))})
 assert len(checks)>=2 and checks[0]['converter_GT_vs_manual_error_m']<1e-6
 maxerr=max(x['converter_GT_vs_manual_error_m'] for x in checks);assert maxerr<.1
 for p,h in hashes.items():assert sha(p)==h
 scenes={x['token']:x for x in json.loads((metadata/'scene.json').read_text())};scene=scenes[i['scene_token']]
 for name,rows in [('metrics.csv',details),('native_alignment.csv',align),('manual_GT_verification.csv',checks)]:
  with open(d/name,'w') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 result={'sample_token':t,'next_sample_token':nt,'scene_token':i['scene_token'],'scene_name':scene['name'],'scene_description':scene['description'],'scenario':row['scenario'],'threshold':threshold,'GT_instance_index':iid,'GT_instance_token':instance_token,'GT_class':str(i['gt_names'][gi]),'primary_planning_metric':'project_Avg_L2_m','primary_collision_metric':'project_Avg_Collision_pct','source_score_threshold_main':.2,'diagnostic_score_threshold':.05,'manual_future_points_verified':len(checks),'manual_GT_max_discrepancy_m':maxerr,'native_source_sha256_unchanged':hashes,'metrics':details,'figure_pdf':str(d/'representative_case.pdf'),'figure_png':str(d/'representative_case.png')}
 (d/'case_metadata.json').write_text(json.dumps(result,indent=2));(OUT/'experiment3_manifest.json').write_text(json.dumps(result,indent=2));print('EXPERIMENT 3 DONE',json.dumps(result),flush=True)
if __name__=='__main__':main()
