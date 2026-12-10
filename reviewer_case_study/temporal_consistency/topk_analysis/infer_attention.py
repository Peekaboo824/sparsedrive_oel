#!/usr/bin/env python
"""Strict checkpoint, native attention/query extraction on all Boston scenes."""
import argparse,functools,gc,hashlib,json,os,random,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader,Subset
from mmcv import Config
from mmcv.parallel import collate,scatter,DataContainer
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
OUT=Path(__file__).resolve().parent;CASE=OUT.parents[1];ROOT=CASE.parent;sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.models.detection3d.decoder import decode_box
from projects.mmdet3d_plugin.core.box3d import CNS

def resolve(path):
 p=Path(path)
 if p.is_file():return str(p.resolve())
 for part in ['samples/','sweeps/']:
  if part in str(path):
   p=ROOT/'data/nuscenes'/part/str(path).split(part,1)[1]
   if p.is_file():return str(p.resolve())
 raise FileNotFoundError(path)

def reset(net):
 net.head.det_head.instance_bank.reset();net.head.map_head.instance_bank.reset();net.head.motion_plan_head.instance_queue.reset()

class CurrentFrame:
 def __init__(self,ds):self.ds=ds
 def __len__(self):return len(self.ds)
 def __getitem__(self,j):
  ds=self.ds;info=ds.get_data_info(j);info['aug_config']=ds.get_augmentation();d=ds.pipeline(info)
  return {'native':d,'index':j,'token':DataContainer(ds.data_infos[j]['token'],cpu_only=True)}

def initworker(i):cv2.setNumThreads(0);torch.set_num_threads(1);np.random.seed(i);random.seed(i)
def cpu(x):return x.detach().cpu().numpy()

def run(method,args,cfg,ds,plan):
 dest=OUT/'inference'/method;dest.mkdir(parents=True,exist_ok=True)
 signature=hashlib.sha256(((OUT/'runtime_config.py').read_text()+json.dumps(plan['input_manifest'],sort_keys=True)+method+'native-topk-v1').encode()).hexdigest()
 scenes=plan['worker_scenes'][args.worker];todo=[];skipped=0
 for s in scenes:
  p=dest/(s+'.npz')
  if p.exists():
   with np.load(p) as z:assert str(z['signature'])==signature and len(z['sample_tokens'])==len(plan['scene_indices'][s]);skipped+=len(z['sample_tokens'])
  else:todo.append(s)
 prefix=OUT/('progress_'+method+'_worker'+str(args.worker)+'.json')
 if not todo:
  previous=json.loads(prefix.read_text());previous.update(finished=True,completed_frames=plan['worker_frames'][args.worker]);prefix.write_text(json.dumps(previous,indent=2));return
 groups=[todo[j:j+args.batch_size] for j in range(0,len(todo),args.batch_size)];seq=[];spec=[];batches=[]
 for gi,group in enumerate(groups):
  for t in range(max(len(plan['scene_indices'][s]) for s in group)):
   start=len(seq);seq.extend(plan['scene_indices'][s][min(t,len(plan['scene_indices'][s])-1)] for s in group);batches.append(list(range(start,len(seq))));spec.append((gi,t,group))
 wrapped=CurrentFrame(ds);j=seq[0];original=ds[j];current=wrapped[j]['native']
 for k in ['img','projection_mat','image_wh','timestamp','gt_ego_fut_cmd']:
  a=original[k].data if hasattr(original[k],'data') and not torch.is_tensor(original[k]) else original[k];b=current[k].data if hasattr(current[k],'data') and not torch.is_tensor(current[k]) else current[k];assert np.array_equal(np.asarray(a),np.asarray(b)),k
 random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 net=build_detector(cfg.model);wrap_fp16_model(net);ck=torch.load(plan['checkpoints'][method],map_location='cpu');state={k[7:] if k.startswith('module.') else k:v for k,v in ck['state_dict'].items()};net.load_state_dict(state,strict=True);del ck,state;gc.collect();net.cuda().eval();reset(net)
 loader=DataLoader(Subset(wrapped,seq),batch_sampler=batches,num_workers=4,pin_memory=True,collate_fn=functools.partial(collate,samples_per_gpu=args.batch_size),worker_init_fn=initworker)
 complete=skipped;started=time.time();active=-1;buffers={};checks=0;last=0
 def flush():
  for s,buf in buffers.items():
   tokens=[r['sample_token'] for r in buf];assert tokens==[ds.data_infos[j]['token'] for j in plan['scene_indices'][s]]
   z={k:np.stack([r[k] for r in buf]) for k in buf[0] if k!='sample_token'};z.update(sample_tokens=np.array(tokens),scene_token=np.array(s),signature=np.array(signature),batch_size=np.array(len(buffers)))
   temp=dest/(s+'.tmp.npz');np.savez_compressed(temp,**z);os.replace(temp,dest/(s+'.npz'))
 def progress(finished=False):
  elapsed=time.time()-started;r={'method':method,'worker':args.worker,'completed_frames':complete,'total_frames':plan['worker_frames'][args.worker],'elapsed_s':elapsed,'new_frames_per_s':(complete-skipped)/max(elapsed,.01),'batch_size':args.batch_size,'native_decoder_equality_batches':checks,'native_input_equal':True,'finished':finished,'peak_cuda_MiB':torch.cuda.max_memory_allocated()/2**20};prefix.write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
 with torch.no_grad():
  for item,(gi,t,group) in zip(loader,spec):
   if gi!=active:
    if buffers:flush()
    buffers={s:[] for s in group};active=gi;reset(net)
   d=scatter(item['native'],[0])[0];outs=net.head(net.extract_feat(d['img']),d);det,motion=outs[0],outs[2];bs=len(group)
   probabilities=det['classification'][-1].sigmoid();confidence,labels=probabilities.max(-1);anchors=det['prediction'][-1];boxes=decode_box(anchors);assert 'instance_id' in det
   _,ids=confidence.topk(net.head.det_head.decoder.num_output,dim=1,sorted=net.head.det_head.decoder.sorted)
   quality=det['quality'][-1][...,CNS].sigmoid();scores=torch.gather(confidence*quality,1,ids);scores,order=scores.sort(dim=1,descending=True);ids=torch.gather(ids,1,order)
   modes=motion['classification'][-1].argmax(-1);reg=motion['prediction'][-1];bi=torch.arange(bs,device=reg.device)[:,None];qi=torch.arange(reg.shape[1],device=reg.device)[None,:];nextxy=reg[bi,qi,modes,0]+anchors[...,:2]
   attention=outs[4]['attn_weights_gnn'][:,-1,:-1];pool=outs[4]['topk_indices_det'];assert attention.shape==(bs,50) and pool.shape==(bs,50)
   rawplan=outs[3]['classification'][-1].reshape(bs,3,6);commands=d['gt_ego_fut_cmd'].argmax(-1);chosen=rawplan[torch.arange(bs,device=rawplan.device),commands];pp=chosen.softmax(-1);entropy=-(pp*(pp+1e-9).log()).sum(-1)
   arrays={'boxes':cpu(boxes),'labels':cpu(labels).astype(np.int16),'raw_confidence':cpu(confidence),'quality_confidence':cpu(confidence*quality),'motion_next_xy':cpu(nextxy),'motion_modes':cpu(modes).astype(np.int8),'decoder_query_ids':cpu(ids).astype(np.int16),'decoder_scores':cpu(scores),'attention_pool_query_ids':cpu(pool).astype(np.int16),'attention_values':cpu(attention),'planning_logits':cpu(chosen),'planning_entropy':cpu(entropy),'GT_command':cpu(commands)}
   for k in plan['K_values']:
    _,att_idx=torch.topk(attention,k=k,dim=-1);arrays['top'+str(k)+'_query_ids']=cpu(torch.gather(pool,1,att_idx)).astype(np.int16)
   if checks<3:
    reference=net.head.det_head.decoder.decode(det['classification'],det['prediction'],det.get('instance_id'),det.get('quality'))
    mm=net.head.motion_plan_head.motion_decoder.decode(det['classification'],det['prediction'],det.get('instance_id'),det.get('quality'),motion)
    for b in range(bs):
     idx=arrays['decoder_query_ids'][b];assert np.array_equal(reference[b]['boxes_3d'].numpy(),arrays['boxes'][b,idx]);assert np.allclose(reference[b]['scores_3d'].numpy(),arrays['decoder_scores'][b],atol=1e-7);assert np.array_equal(reference[b]['labels_3d'].numpy(),arrays['labels'][b,idx]);assert np.allclose(mm[b]['trajs_3d'].numpy()[np.arange(len(idx)),arrays['motion_modes'][b,idx],0],arrays['motion_next_xy'][b,idx],atol=1e-6)
    checks+=1
   for b,s in enumerate(group):
    if t>=len(plan['scene_indices'][s]):continue
    j=int(item['index'][b]);info=ds.data_infos[j];token=item['token'].data[0][b];assert token==info['token'] and info['scene_token']==s;assert abs(float(d['timestamp'][b])-info['timestamp']/1e6)<1e-6
    r={k:v[b] for k,v in arrays.items()};r.update(sample_token=token,dataset_index=np.array(j),timestamp=np.array(info['timestamp']));buffers[s].append(r);complete+=1
   if complete-last>=200:progress();last=complete
  flush();progress(True)
 del net,loader;gc.collect();torch.cuda.empty_cache()

def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--memory-fraction',type=float,default=.16);p.add_argument('--method',choices=['all','zeroshot','planning_only','oel'],default='all');args=p.parse_args();torch.set_num_threads(1);cv2.setNumThreads(0);torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0)
 plan=json.loads((OUT/'protocol.json').read_text());cfg=Config.fromfile(str(OUT/'runtime_config.py'));ds=build_dataset(cfg.data.test);assert len(ds)==plan['n_frames']
 for i in ds.data_infos:
  i['lidar_path']=resolve(i['lidar_path'])
  for cam in i['cams'].values():cam['data_path']=resolve(cam['data_path'])
 for m in (['zeroshot','planning_only','oel'] if args.method=='all' else [args.method]):run(m,args,cfg,ds,plan)
 print('WORKER COMPLETE',args.worker,flush=True)
if __name__=='__main__':main()
