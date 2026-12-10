#!/usr/bin/env python
"""Real-output figures using audited existing BEVRender/map/corner functions.
No imports, registration, monkeypatches or writes into project modules.
"""
import ast,csv,json,os,shutil
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from analyze import ROOT,OUT,PATHS,load,match,gt_agents,write_csv
VIS=OUT/'visualizations';VIS.mkdir(exist_ok=True)
METHODS=['zeroshot','planning_only','oel']
NAMES=['Zero-shot','Planning + Map adaptation (Evo=0)','OEL-AD']
# Identical semantic colors across all three methods.
C={'gt_ego':'#168347','pred_ego':'#e87912','gt_box':'#777777','pred_box':'#2463ba','gt_agent':'#009da6','pred_agent':'#c32f91'}

def original_render_helpers():
 utils=ROOT/'projects/mmdet3d_plugin/datasets/utils.py';tree=ast.parse(utils.read_text());fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='box3d_to_corners')
 ns={'np':np,'torch':torch,'W':3,'L':4,'H':5,'YAW':6};exec(compile(ast.Module(body=[fun],type_ignores=[]),str(utils),'exec'),ns)
 p=ROOT/'tools/visualization/bev_render.py';cls=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='BEVRender')
 ns.update({'plt':plt,'os':os,'matplotlib':matplotlib,'COLOR_VECTORS':['cornflowerblue','royalblue','slategrey']})
 exec(compile(ast.Module(body=[cls],type_ignores=[]),str(p),'exec'),ns)
 return ns['box3d_to_corners'],ns['BEVRender']
CORNERS,BEV=original_render_helpers()

def draw_boxes(ax,boxes,color,style='-',alpha=1,lw=1):
 if len(boxes)==0:return
 for p in CORNERS(boxes)[:,[0,3,7,4,0],:2]:ax.plot(p[:,0],p[:,1],color=color,ls=style,alpha=alpha,lw=lw)
def line(ax,p,color,style='-',lw=2,ms=3,**kw):
 p=np.asarray(p);ax.plot(p[:,0],p[:,1],ls=style,color=color,linewidth=lw,marker='o',markersize=ms,**kw)
def trajectory(info,r,gi):
 idx,mat,ps=match(info,r)
 if gi not in mat:return None,None
 pi,ce=mat[gi];mode=int(r['trajs_score'][pi].argmax());traj=r['trajs_3d'][pi,mode,:6]
 return np.concatenate([r['boxes_3d'][pi:pi+1,:2],traj]),mode

def render(info,maps,row,target,full=False,small=False):
 token=info['token'];fig,axes=plt.subplots(1,3,figsize=(18,8 if not small else 6.4),sharex=True,sharey=True)
 alltraj=np.concatenate([maps[m][token]['final_planning'] for m in METHODS])
 gi=int(float(row['key_gt_index'])) if row.get('key_gt_index') else None
 if full:limits=(-45,45,-45,45)
 else:limits=(-18,18,-18,25)
 # Same coordinate window for every method; same default across all cases.
 gt_ego=np.concatenate([np.zeros((1,2)),info['gt_ego_fut_trajs'].cumsum(0)])
 gidx,_=gt_agents(info)
 for ax,m,name in zip(axes,METHODS,NAMES):
  r=maps[m][token];idx,mat,ps=match(info,r)
  renderer=BEV.__new__(BEV);renderer.axes=ax;renderer.plot_choices={'map':True}
  renderer.draw_map_gt({'map_infos':info['map_annos']})
  for l in ax.lines:l.set(alpha=.25,lw=.9,marker=None)
  draw_boxes(ax,info['gt_boxes'][gidx],C['gt_box'],'--',.55,.85)
  draw_boxes(ax,r['boxes_3d'][ps],C['pred_box'],'-',.8,1.2)
  # Top-1 predicted motion for all displayed dynamic agents; never cumsum again.
  for pi in ps:
   if int(r['labels_3d'][pi]) in [5,9]:continue
   mode=int(r['trajs_score'][pi].argmax());tr=np.concatenate([r['boxes_3d'][pi:pi+1,:2],r['trajs_3d'][pi,mode,:6]])
   ax.plot(tr[:,0],tr[:,1],color=C['pred_box'],alpha=.25,lw=.8)
  # All valid GT motions are identical across panels; valid prefix only.
  for j in gidx:
   mask=info['gt_agent_fut_masks'][j,:6].astype(bool)
   if not mask[0] or info['gt_names'][j] in ['barrier','traffic_cone']:continue
   gt=info['gt_agent_fut_trajs'][j,:6].cumsum(0)+info['gt_boxes'][j,:2]
   p=np.concatenate([info['gt_boxes'][j:j+1,:2],gt[mask]])
   ax.plot(p[:,0],p[:,1],color=C['gt_agent'],alpha=.3,ls='--',lw=.9)
  draw_boxes(ax,np.array([[0,.5,-1.06,4.08,1.73,1.56,np.pi/2]]),'#222222','-',1,1.2)
  line(ax,gt_ego,C['gt_ego'],'-',2.9,4,zorder=7)
  line(ax,np.concatenate([np.zeros((1,2)),r['final_planning']]),C['pred_ego'],'-',2.7,3,zorder=8)
  text='3s mean L2: %.3f m\nGT matches: %d / %d; predictions: %d'%(float(row['L2_'+m]),len(mat),len(idx),len(ps))
  text+='\nGT ego travel: %.3f m'%float(np.linalg.norm(info['gt_ego_fut_trajs'],axis=1).sum())
  if not row.get('context_frame') and row.get('common_ADE_'+m) not in [None,'','nan']:
   text+='\nCommon-3-agent mean ADE: %.2f m'%float(row['common_ADE_'+m])
  if gi is not None:
   gt=info['gt_agent_fut_trajs'][gi,:6].cumsum(0)+info['gt_boxes'][gi,:2]
   line(ax,np.concatenate([info['gt_boxes'][gi:gi+1,:2],gt]),C['gt_agent'],'--',2.5,3,zorder=9)
   draw_boxes(ax,info['gt_boxes'][gi:gi+1],C['gt_agent'],'--',1,2)
   pred,mode=trajectory(info,r,gi)
   if pred is not None:
    line(ax,pred,C['pred_agent'],'-',2.5,3,zorder=10)
    e=np.linalg.norm(pred[1:]-gt,axis=1)
    text+='\nKey agent ADE/FDE: %.2f / %.2f m (mode %d)'%(e.mean(),e[-1],mode)
   else:text+='\nKey GT agent: unmatched at score >= 0.2'
   xy=info['gt_boxes'][gi,:2];ax.text(xy[0]+.6,xy[1]+.6,'GT agent #%d'%int(info['instance_inds'][gi]),fontsize=8,color='#005d64',clip_on=True)
  else:text+='\nNo common relevant agent with improved prediction'
  ax.text(.02,.98,text,transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='#cccccc',alpha=.93),zorder=20)
  ax.set(xlim=limits[:2],ylim=limits[2:],xlabel='LiDAR x (m)',title=name)
  ax.set_aspect('equal');ax.grid(alpha=.15);ax.scatter([0],[0],s=45,c='#111111',marker='x',zorder=11)
 axes[0].set_ylabel('LiDAR y (m)')
 handles=[Line2D([0],[0],color=C[k],ls='--' if k in ['gt_box','gt_agent'] else '-',lw=2,label=lab) for k,lab in [('gt_ego','Ego GT'),('pred_ego','Ego plan'),('gt_box','GT box'),('pred_box','Predicted box'),('gt_agent','Agent GT'),('pred_agent','Key agent top-1')]]
 fig.legend(handles=handles,loc='lower center',ncol=6,fontsize=10)
 tier='One key-agent prediction improves; other matched agent worsens; detection recall falls' if row.get('secondary_pass')=='True' else 'Planning improvement only; no supporting agent improvement'
 if row.get('evidence_caption'):tier=row['evidence_caption']
 if row.get('context_frame'):tier='Temporal context; evidence classification applies to the selected center frame'
 fig.suptitle('Boston | %s | %s\n%s'%(info.get('scene_name',info['scene_token']),token,tier),fontsize=11,y=.97)
 fig.subplots_adjust(top=.87,bottom=.13,left=.05,right=.99,wspace=.05)
 fig.savefig(str(target)+'.png',dpi=160 if not small else 95)
 if not small:fig.savefig(str(target)+'.pdf')
 plt.close(fig)

def cameras(info,d):
 cams=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
 fig,axs=plt.subplots(2,3,figsize=(16,6.8));paths={}
 for ax,c in zip(axs.flat,cams):
  rel=info['cams'][c]['data_path'];p=Path(rel)
  if not p.is_file():
   tail=rel.split('data/nuscenes/')[-1];p=ROOT/'data/nuscenes'/tail
  if p.is_file():
   ax.imshow(Image.open(p));paths[c]=str(p)
   if c=='CAM_FRONT':shutil.copyfile(p,d/'front_camera_original.jpg')
  else:ax.text(.2,.5,'Image unavailable')
  ax.set_title(c,fontsize=10);ax.axis('off')
 fig.suptitle('Unmodified camera scene content | '+info['token'],fontsize=10);fig.tight_layout();fig.savefig(d/'camera_mosaic.jpg',dpi=140);plt.close(fig)
 (d/'camera_sources.json').write_text(json.dumps(paths,indent=2))
 return len(paths)

def distributions():
 rows=[r for r in csv.DictReader(open(OUT/'planning_all_matched.csv')) if r['valid_ego_3s']=='True'];stats=json.loads((OUT/'statistics.json').read_text())
 fig,axs=plt.subplots(1,2,figsize=(12,4.8))
 for m,n in zip(METHODS,NAMES):
  v=np.sort([float(r['L2_'+m]) for r in rows]);axs[0].plot(v,np.arange(1,len(v)+1)/len(v),label=n)
 axs[0].set(xlabel='Planning 3s mean L2 (m)',ylabel='Empirical CDF',xlim=(0,6));axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
 z=np.array([float(r['L2_zeroshot']) for r in rows]);o=np.array([float(r['L2_oel']) for r in rows]);axs[1].scatter(z,o,s=6,alpha=.18)
 c=list(csv.DictReader(open(OUT/'planning_candidates.csv')));axs[1].scatter([float(r['L2_zeroshot']) for r in c],[float(r['L2_oel']) for r in c],s=25,c='#e87912',label='Strict candidates (%d)'%len(c))
 axs[1].axvline(stats['thresholds']['zeroshot_min_q90'],ls='--',c='gray');axs[1].axhline(stats['thresholds']['oel_max_q30'],ls='--',c='gray');axs[1].plot([0,8],[0,8],ls=':',c='gray');axs[1].set(xlabel='Zero-shot 3s L2 (m)',ylabel='OEL-AD 3s L2 (m)',xlim=(0,8),ylim=(0,6));axs[1].legend();fig.tight_layout();fig.savefig(VIS/'planning_distribution.png',dpi=180);fig.savefig(VIS/'planning_distribution.pdf');plt.close(fig)

def sensitivity(maps,infos,rows):
 lookup={i['token']:i for i in infos};out=[]
 for row in rows:
  token=row['sample_token'];info=lookup[token]
  for th in [.05,.1,.2,.3]:
   rec={'sample_token':token,'threshold':th}
   for m in METHODS:
    idx,mat,ps=match(info,maps[m][token],th);rec[m+'_matches']=len(mat);rec[m+'_predictions']=len(ps);rec[m+'_gt_count']=len(idx)
   out.append(rec)
 write_csv('detection_threshold_sensitivity.csv',out)

def main():
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp']);maps={m:load(OUT/(m+'_compact_v3.pkl'))['samples'] for m in METHODS}
 scenes={s['token']:s for s in json.loads((ROOT/'data/nuscenes/v1.0-trainval/scene.json').read_text())}
 for i in infos:i['scene_name']=scenes[i['scene_token']]['name'];i['scene_description']=scenes[i['scene_token']]['description']
 lookup={i['token']:i for i in infos};rows=sorted(list(csv.DictReader(open(OUT/'recommended_cases.csv'))),key=lambda r:int(r['gallery_order']));rank={r['sample_token']:r for r in csv.DictReader(open(OUT/'case_study_ranking.csv'))}
 manifest=[]
 for row in rows:
  token=row['sample_token'];i=lookup[token];d=VIS/token;d.mkdir(exist_ok=True)
  render(i,maps,row,d/'comparison');render(i,maps,row,d/'comparison_full',full=True);nc=cameras(i,d)
  if row.get('secondary_pass')=='True':
   controls=[a for a in csv.DictReader(open(OUT/'agent_metrics.csv')) if a['sample_token']==token and str(a['gt_index'])!=str(row.get('key_gt_index'))]
   for a in controls:
    rr=dict(row);rr['key_gt_index']=a['gt_index'];rr['evidence_caption']='Same-frame control agent: OEL-AD motion prediction is worse than Zero-shot'
    render(i,maps,rr,d/('comparison_control_agent_'+a['instance_index']))
  (d/'case_metadata.json').write_text(json.dumps({'scene_name':i['scene_name'],'description':i['scene_description'],'sample_token':token,'scene_token':i['scene_token'],'timestamp':i['timestamp'],'command':row['command'],'ego_gt_3s_endpoint':i['gt_ego_fut_trajs'].sum(0).tolist(),'key_agent_gt_index':row.get('key_gt_index')},indent=2))
  # Five actual consecutive samples, token-resolved independently in each method.
  center=next(j for j,x in enumerate(infos) if x['token']==token);frames=[];seq=[]
  for j in range(max(0,center-2),min(len(infos),center+3)):
   x=infos[j];t=x['token']
   if x['scene_token']!=i['scene_token'] or not all(t in maps[m] for m in METHODS):continue
   rr=dict(row);rr['sample_token']=t;rr['context_frame']=(t!=token)
   gt=x['gt_ego_fut_trajs'].cumsum(0)
   for m in METHODS:rr['L2_'+m]=float(np.linalg.norm(maps[m][t]['final_planning']-gt,axis=-1).mean())
   # GT object index may change between samples: match stored instance index instead.
   rr['key_gt_index']=''
   if row.get('key_instance_index'):
    ids=np.asarray(x['instance_inds']);ix=np.flatnonzero(ids==int(row['key_instance_index']))
    if len(ix):rr['key_gt_index']=int(ix[0])
   path=d/('sequence_%02d'%len(seq));render(x,maps,rr,path,small=True)
   with Image.open(str(path)+'.png') as im:frames.append(im.convert('RGB').resize((1440,512)))
   seq.append({'sample_token':t,'timestamp':x['timestamp'],'valid_3s':bool(x['gt_ego_fut_masks'].all()),'png':str(path)+'.png'})
  if frames:frames[0].save(d/'sequence.gif',save_all=True,append_images=frames[1:],duration=500,loop=0)
  (d/'sequence_tokens.json').write_text(json.dumps(seq,indent=2))
  manifest.append({'sample_token':token,'scene_token':i['scene_token'],'scene_name':i['scene_name'],'directory':str(d),'camera_count':nc,'sequence_frames':len(frames)})
  print('Rendered',token,flush=True)
 sensitivity(maps,infos,list(csv.DictReader(open(OUT/'planning_candidates.csv'))));distributions()
 (OUT/'visualization_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
