#!/usr/bin/env python
"""Invoke get_evo_loss itself with no perception/motion GT passed to the model."""
import argparse,copy,functools,gc,hashlib,json,os,random,sys,time
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,torch
from torch.utils.data import DataLoader,Subset
from mmcv import Config
from mmcv.parallel import collate,scatter,DataContainer
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
OUT=Path(__file__).resolve().parent;ROOT=next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir());CASE=ROOT/'reviewer_case_study';sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import projects.mmdet3d_plugin
ALLOWED={'img','projection_mat','image_wh','timestamp','img_metas','gt_ego_fut_cmd','next_img','next_img_metas','next_projection_mat','next_image_wh'}
META={'T_global','T_global_inv','timestamp','sample_idx','scene_token','lidar2img','img_shape','pad_shape','ori_shape','filename','img_norm_cfg'}

def resolve(path):
 p=Path(path)
 if p.is_file():return str(p.resolve())
 for part in ['samples/','sweeps/']:
  if part in str(path):
   p=ROOT/'data/nuscenes'/part/str(path).split(part,1)[1]
   if p.is_file():return str(p.resolve())
 raise FileNotFoundError(path)
def reset(net):net.head.det_head.instance_bank.reset();net.head.map_head.instance_bank.reset();net.head.motion_plan_head.instance_queue.reset()
class PairFrame:
 def __init__(self,ds):self.ds=ds
 def __len__(self):return len(self.ds)
 def __getitem__(self,j):
  native=self.ds[j];d={k:v for k,v in native.items() if k in ALLOWED}
  for key in ['img_metas','next_img_metas']:
   meta=d[key].data;assert isinstance(meta,dict);d[key]=DataContainer({k:v for k,v in meta.items() if k in META},cpu_only=True)
  return {'native':d,'index':j,'token':DataContainer(self.ds.data_infos[j]['token'],cpu_only=True)}
def workerinit(i):cv2.setNumThreads(0);torch.set_num_threads(1);random.seed(i);np.random.seed(i)
def cpu(t):return t.detach().cpu().numpy()

def run(method,args,cfg,ds,plan):
 dest=OUT/'native_inference'/method;dest.mkdir(exist_ok=True,parents=True);scenes=plan['worker_scenes'][args.worker];signature=hashlib.sha256(((OUT/'runtime_config.py').read_text()+json.dumps(plan['input_manifest'],sort_keys=True)+method+'stage2-v3-matching-noGT-v1').encode()).hexdigest();todo=[];skipped=0
 progresspath=OUT/('progress_'+method+'_worker'+str(args.worker)+'.json')
 for s in scenes:
  p=dest/(s+'.npz')
  if p.exists():
   with np.load(p) as z:assert str(z['signature'])==signature and len(z['sample_tokens'])==len(plan['scene_indices'][s]);skipped+=len(z['sample_tokens'])
  else:todo.append(s)
 if not todo:return
 groups=[todo[j:j+args.batch_size] for j in range(0,len(todo),args.batch_size)];seq=[];spec=[];batches=[]
 for gi,group in enumerate(groups):
  for step in range(max(len(plan['scene_indices'][s]) for s in group)):
   start=len(seq);seq.extend(plan['scene_indices'][s][min(step,len(plan['scene_indices'][s])-1)] for s in group);batches.append(list(range(start,len(seq))));spec.append((gi,step,group))
 random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);net=build_detector(cfg.model);wrap_fp16_model(net);ck=torch.load(plan['checkpoints'][method],map_location='cpu');net.load_state_dict({k[7:] if k.startswith('module.') else k:v for k,v in ck['state_dict'].items()},strict=True);del ck;gc.collect();net.cuda().eval()
 loader=DataLoader(Subset(PairFrame(ds),seq),batch_sampler=batches,num_workers=4,pin_memory=True,collate_fn=functools.partial(collate,samples_per_gpu=args.batch_size),worker_init_fn=workerinit)
 buffers={};active=-1;complete=skipped;last=0;start=time.time();checks=[];native_call_count=0
 def flush():
  for s,buf in buffers.items():
   assert [r['sample_token'] for r in buf]==[ds.data_infos[j]['token'] for j in plan['scene_indices'][s]];z={k:np.stack([r[k] for r in buf]) for k in buf[0] if k!='sample_token'};z.update(sample_tokens=np.array([r['sample_token'] for r in buf]),scene_token=np.array(s),signature=np.array(signature),batch_size=np.array(len(buffers)));temp=dest/(s+'.tmp.npz');np.savez_compressed(temp,**z);os.replace(temp,dest/(s+'.npz'))
 def progress(finished=False):
  r={'method':method,'worker':args.worker,'completed_frames':complete,'total_frames':plan['worker_frames'][args.worker],'elapsed_s':time.time()-start,'frames_per_s':(complete-skipped)/max(time.time()-start,.01),'native_get_evo_calls':native_call_count,'checked_native_batches':len(checks),'batch_size':args.batch_size,'finished':finished,'peak_cuda_MiB':torch.cuda.max_memory_allocated()/2**20};progresspath.write_text(json.dumps(r,indent=2));(OUT/('native_checks_'+method+'_worker'+str(args.worker)+'.json')).write_text(json.dumps(checks,indent=2));print(json.dumps(r),flush=True)
 with torch.no_grad():
  for item,(gi,step,group) in zip(loader,spec):
   if gi!=active:
    if buffers:flush()
    buffers={s:[] for s in group};active=gi;reset(net)
   d=scatter(item['native'],[0])[0];assert set(d)<=ALLOWED and all(set(meta)<=META for meta in d['img_metas']+d['next_img_metas']);bs=len(group);features=net.extract_feat(d['img']);outs=net.head(features,d)
   capture={};calls=[]
   def hook(module,aa,output):
    capture['det']=output[0];capture['distinct']=module is not net.head;capture['eval']=not module.training;capture['timestamp']=aa[1]['timestamp'].detach().clone();capture['no_GT']=set(aa[1])<=ALLOWED and all(set(meta)<=META for meta in aa[1]['img_metas'])
   hh=net.head.register_forward_hook(hook);original=torch.nn.functional.l1_loss
   def l1(pred,target,*aa,**kw):calls.append((pred.detach().clone(),target.detach().clone()));return original(pred,target,*aa,**kw)
   before_anchor=net.head.det_head.instance_bank.cached_anchor.detach().clone() if len(checks)<3 else None
   try:
    with patch('torch.nn.functional.l1_loss',side_effect=l1):native=net.get_evo_loss(outs,d,features)['loss_evo']
   finally:hh.remove()
   native_call_count+=1;assert capture['distinct'] and capture['eval'] and capture['no_GT'];assert torch.equal(capture['timestamp'],d['timestamp'])
   if before_anchor is not None:assert torch.equal(before_anchor,net.head.det_head.instance_bank.cached_anchor)
   att=outs[4]['attn_weights_gnn'][:,-1,:-1];pool=outs[4]['topk_indices_det'];_,order=torch.topk(att,k=10,dim=-1);qids=torch.gather(pool,1,order);rawplan=outs[3]['classification'][-1].reshape(bs,3,6);cmd=d['gt_ego_fut_cmd'].argmax(-1);logits=rawplan[torch.arange(bs,device=att.device),cmd];p=logits.softmax(-1);entropy=-(p*(p+1e-9).log()).sum(-1)
   teacher_xy=capture['det']['prediction'][-1][...,:2].detach();teacher_conf=capture['det']['classification'][-1].sigmoid().max(-1).values;frame_arrays=[];expected_losses=[];callindex=0
   for b,s in enumerate(group):
    q=qids[b];modes=outs[2]['classification'][-1][b,q].argmax(-1);first=outs[2]['prediction'][-1][b,q,modes,0]+outs[0]['prediction'][-1][b,q,:2];T=d['next_img_metas'][b]['T_global_inv']@d['img_metas'][b]['T_global'];T=torch.from_numpy(T).to(device=first.device,dtype=torch.float32);hom=torch.cat([first,torch.zeros(10,1,device=first.device),torch.ones(10,1,device=first.device)],-1);projected=(hom@T.T)[:,:2]
    target_ids=torch.nonzero(teacher_conf[b]>.4,as_tuple=True)[0];gate=bool(entropy[b]>.2);nearest=torch.full((10,),-1,device=first.device,dtype=torch.long);res=torch.full((10,2),float('nan'),device=first.device);distance=torch.full((10,),float('nan'),device=first.device)
    if len(target_ids):
     distances=torch.norm(teacher_xy[b,target_ids][None]-projected[:,None],dim=-1);distance,ix=distances.min(-1);nearest=target_ids[ix];res=projected-teacher_xy[b,nearest]
    spatial=distance<2.;used=spatial & gate;nused=int(used.sum())
    if nused:
     actualpred,actualtarget=calls[callindex];callindex+=1;assert torch.allclose(actualpred,projected[used],atol=1e-5,rtol=1e-5) and torch.allclose(actualtarget,teacher_xy[b,nearest[used]],atol=1e-5,rtol=1e-5);loss=original(projected[used],teacher_xy[b,nearest[used]]);expected_losses.append(loss);frame_l1=float(loss);frame_l2=float(torch.norm(res[used],dim=-1).mean())
    else:frame_l1=float('nan');frame_l2=float('nan')
    j=int(item['index'][b]);info=ds.data_infos[j];assert item['token'].data[0][b]==info['token'];hasnext=j+1<len(ds) and ds.data_infos[j+1]['scene_token']==s;dt=(ds.data_infos[j+1]['timestamp']-info['timestamp'])/1e6 if hasnext else float('nan');eligible=hasnext and .4<dt<.6
    frame_arrays.append({
     'current_xy':cpu(outs[0]['prediction'][-1][b,:,:2]),
     'current_labels':cpu(outs[0]['classification'][-1][b].argmax(-1)).astype(np.int16),
     'current_raw_confidence':cpu(outs[0]['classification'][-1][b].sigmoid().max(-1).values),
     'current_quality_score':cpu(outs[0]['classification'][-1][b].sigmoid().max(-1).values*outs[0]['quality'][-1][b,:,0].sigmoid()),
     'teacher_labels':cpu(capture['det']['classification'][-1][b].argmax(-1)).astype(np.int16),
     'teacher_quality_score':cpu(teacher_conf[b]*capture['det']['quality'][-1][b,:,0].sigmoid()),
     'dataset_index':np.array(j),'timestamp':np.array(info['timestamp']),'actual_next_timestamp':np.array(ds.data_infos[j+1]['timestamp'] if hasnext else info['timestamp']),'eligible':np.array(eligible),'dt_s':np.array(dt),'top10_query_ids':cpu(q).astype(np.int16),'attention_pool_query_ids':cpu(pool[b]).astype(np.int16),'attention_values':cpu(att[b]),'motion_modes':cpu(modes).astype(np.int8),'prediction_current_xy':cpu(first),'prediction_next_frame_xy':cpu(projected),'T_current_to_next':cpu(T),'teacher_xy':cpu(teacher_xy[b]),'teacher_raw_confidence':cpu(teacher_conf[b]),'nearest_teacher_query_ids':cpu(nearest).astype(np.int16),'nearest_distance_m':cpu(distance),'spatial_valid':cpu(spatial),'used':cpu(used),'planning_logits':cpu(logits[b]),'planning_entropy':cpu(entropy[b]),'entropy_gate':np.array(gate),'n_used':np.array(nused),'frame_L1_m':np.array(frame_l1),'frame_L2_m':np.array(frame_l2),'native_batch_loss':cpu(native),'teacher_timestamp_s':cpu(capture['timestamp'][b]),'GT_command':cpu(cmd[b])})
   assert callindex==len(calls)
   expected=torch.stack(expected_losses).mean() if expected_losses else native.new_tensor(0.);assert torch.allclose(expected,native,atol=1e-5,rtol=1e-5),(expected,native)
   checks.append({'native_call':native_call_count,'batch_size':bs,'native_loss':float(native),'recomputed_loss':float(expected),'successful_frame_calls':len(calls),'no_perception_motion_GT_passed':True,'distinct_eval_teacher':True,'teacher_retains_native_current_timestamp':True,'live_cache_unchanged_checked':before_anchor is not None})
   for b,s in enumerate(group):
    if step>=len(plan['scene_indices'][s]):continue
    row=frame_arrays[b];row['sample_token']=item['token'].data[0][b];buffers[s].append(row);complete+=1
   if complete-last>=160:progress();last=complete
   del capture,calls,outs,features,frame_arrays
  flush();progress(True)
 del net,loader;gc.collect();torch.cuda.empty_cache()

def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--memory-fraction',type=float,default=.24);p.add_argument('--method',choices=['v3'],default='v3');args=p.parse_args();torch.set_num_threads(1);cv2.setNumThreads(0);torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0);plan=json.loads((OUT/'protocol.json').read_text());cfg=Config.fromfile(str(OUT/'runtime_config.py'));cfg.data.test.pop('samples_per_gpu',None);ds=build_dataset(cfg.data.test);assert len(ds)==3727
 for i in ds.data_infos:
  i['lidar_path']=resolve(i['lidar_path'])
  for camera in i['cams'].values():camera['data_path']=resolve(camera['data_path'])
 for m in [args.method]:run(m,args,cfg,ds,plan)
 print('NATIVE WORKER COMPLETE',args.worker,flush=True)
if __name__=='__main__':main()
