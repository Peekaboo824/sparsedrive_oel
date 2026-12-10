#!/usr/bin/env python
"""Native fp16 inference with independent chronological scenes in batch slots.
No scenes share temporal memory: each slot remains in one scene until all slots
finish; repeated tail padding is never saved. All caches reset between groups.
"""
import argparse,functools,gc,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
import cv2
from torch.utils.data import DataLoader,Subset
from mmcv import Config
from mmcv.parallel import collate,scatter,DataContainer
from mmcv.runner import wrap_fp16_model
from mmdet.datasets import build_dataset
from mmdet.models import build_detector
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import projects.mmdet3d_plugin


def resolve(path):
 p=Path(path)
 if p.is_file():return str(p.resolve())
 for part in ['samples/','sweeps/']:
  if part in str(path):
   p=ROOT/'data/nuscenes'/part/str(path).split(part,1)[1]
   if p.is_file():return str(p.resolve())
 raise FileNotFoundError(str(path))


def reset(net):
 net.head.det_head.instance_bank.reset();net.head.map_head.instance_bank.reset();net.head.motion_plan_head.instance_queue.reset()


class CurrentFrame:
 def __init__(self,dataset):self.dataset=dataset
 def __len__(self):return len(self.dataset)
 def __getitem__(self,index):
  ds=self.dataset;info=ds.get_data_info(index);info['aug_config']=ds.get_augmentation();data=ds.pipeline(info)
  return {'native':data,'index':index,'token':DataContainer(ds.data_infos[index]['token'],cpu_only=True)}


def worker_init(index):
 cv2.setNumThreads(0);np.random.seed(index);random.seed(index);torch.set_num_threads(1)


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,required=True);parser.add_argument('--batch-size',type=int,default=4);parser.add_argument('--memory-fraction',type=float,default=.10);parser.add_argument('--calibration',action='store_true');args=parser.parse_args()
 torch.set_num_threads(1);cv2.setNumThreads(0);torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0)
 random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 cfg=Config.fromfile(str(OUT/'source_runtime_config.py'));plan=json.loads((OUT/'evaluation_plan.json').read_text());ds=build_dataset(cfg.data.test)
 assert len(ds)==plan['n_frames']
 for i in ds.data_infos:
  i['lidar_path']=resolve(i['lidar_path'])
  for cam in i['cams'].values():cam['data_path']=resolve(cam['data_path'])
 wrapped=CurrentFrame(ds);dest=OUT/('batch1_smoke/scene_outputs' if args.calibration else 'scene_outputs');dest.mkdir(exist_ok=True,parents=True)
 signature=hashlib.sha256(((OUT/'source_runtime_config.py').read_text()+json.dumps(plan['input_manifest'],sort_keys=True)+'fp16-native-scene-batch-v2').encode()).hexdigest()
 scenes=plan['worker_scenes'][args.worker]
 if args.calibration:
  assert args.batch_size==1
  selected=set(json.loads((OUT/'calibration_scene_manifest.json').read_text())['scene_tokens']);scenes=[s for s in scenes if s in selected]
 expected_frames=sum(len(plan['scene_indices'][s]) for s in scenes);todo=[];skipped=0
 for token in scenes:
  path=dest/(token+'.npz')
  if path.exists():
   z=dict(np.load(path));old_signature=hashlib.sha256(((OUT/'source_runtime_config.py').read_text()+json.dumps(plan['input_manifest'],sort_keys=True)+'fp16-native-v1').encode()).hexdigest()
   assert str(z['signature']) in ([signature,old_signature] if args.calibration else [signature]) and len(z['sample_tokens'])==len(plan['scene_indices'][token]);skipped+=len(z['sample_tokens'])
  else:todo.append(token)
 groups=[todo[j:j+args.batch_size] for j in range(0,len(todo),args.batch_size)]
 sequence=[];spec=[]
 for gi,group in enumerate(groups):
  length=max(len(plan['scene_indices'][s]) for s in group)
  for t in range(length):
   spec.append((gi,t,group))
   sequence.extend(plan['scene_indices'][s][min(t,len(plan['scene_indices'][s])-1)] for s in group)
 # The final group can be smaller; use explicit batch_sampler to preserve slots.
 batches=[];cursor=0
 for gi,t,group in spec:
  batches.append(list(range(cursor,cursor+len(group))));cursor+=len(group)
 print('WORKER',args.worker,'frames',len(sequence),'resumed',skipped,'scenes',len(todo),'batch',args.batch_size,'physical GPU',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
 if not sequence:
  if not args.calibration:
   progress_path=OUT/('progress_worker'+str(args.worker)+'.json')
   previous=json.loads(progress_path.read_text());assert previous['native_input_pipeline_equal'] and previous['native_decode_equality_checks']>=3
   previous.update(finished=True,completed_frames=expected_frames,resume_verified_scenes=len(scenes));progress_path.write_text(json.dumps(previous,indent=2))
  return
 idx=sequence[0];original=ds[idx];current=wrapped[idx]['native']
 for key in ['img','projection_mat','image_wh','timestamp','gt_ego_fut_cmd']:
  a=original[key].data if hasattr(original[key],'data') and not torch.is_tensor(original[key]) else original[key]
  b=current[key].data if hasattr(current[key],'data') and not torch.is_tensor(current[key]) else current[key]
  assert np.array_equal(np.asarray(a),np.asarray(b)),key
 net=build_detector(cfg.model);wrap_fp16_model(net)
 ck=torch.load(plan['checkpoint'],map_location='cpu');net.load_state_dict(ck['state_dict'],strict=True);del ck;gc.collect();net.cuda().eval()
 loader=DataLoader(Subset(wrapped,sequence),batch_sampler=batches,num_workers=4,pin_memory=True,collate_fn=functools.partial(collate,samples_per_gpu=args.batch_size),worker_init_fn=worker_init)
 complete=skipped;start=time.time();native_checks=0;parity=[];active=-1;buffers={};last_progress=0
 def flush():
  for scene,buffer in buffers.items():
   tokens=[r['token'] for r in buffer];expected=[ds.data_infos[i]['token'] for i in plan['scene_indices'][scene]];assert tokens==expected
   arrays={key:np.stack([r[key] for r in buffer]) for key in ['final_planning','legacy_final_planning','raw_logits','post_logits','legacy_post_logits','planning','GT_command','timestamps','indices']}
   arrays.update(sample_tokens=np.array(tokens),scene_token=np.array(scene),signature=np.array(signature),batch_size=np.array(len(buffers)))
   path=dest/(scene+'.tmp.npz');np.savez_compressed(path,**arrays);os.replace(path,dest/(scene+'.npz'))
 def progress(finished=False):
  elapsed=time.time()-start
  r={'worker':args.worker,'completed_frames':complete,'total_frames':expected_frames,'new_frames':complete-skipped,'elapsed_s':elapsed,'frames_per_s':(complete-skipped)/max(elapsed,.01),'native_decode_equality_checks':native_checks,'native_input_pipeline_equal':True,'batch_size':args.batch_size,'finished':finished,'peak_cuda_allocated_MiB':torch.cuda.max_memory_allocated()/2**20}
  (OUT/(('calibration_progress_worker' if args.calibration else 'progress_worker')+str(args.worker)+'.json')).write_text(json.dumps(r,indent=2));
  if not args.calibration:(OUT/('batch_parity_worker'+str(args.worker)+'.json')).write_text(json.dumps(parity,indent=2))
  print(json.dumps(r),flush=True)
 with torch.no_grad():
  for item,(gi,t,group) in zip(loader,spec):
   if active!=gi:
    if buffers:flush()
    buffers={s:[] for s in group};active=gi;reset(net)
   data=scatter(item['native'],[0])[0];bs=len(group)
   features=net.extract_feat(data['img']);outs=net.head(features,data)
   raw=outs[3]['classification'][-1].reshape(bs,3,6);positions=outs[3]['prediction'][-1].reshape(bs,3,6,6,2).cumsum(-2)
   cmds=data['gt_ego_fut_cmd'].argmax(-1);decoder=net.head.motion_plan_head.planning_decoder;assert decoder.use_rescore and decoder.correct_ego_box_offset
   post,final=decoder.select(outs[0],outs[2],raw,positions,data)
   # The historical offset bug is batch-shape-dependent. Audit it with B=1 slices,
   # so supplemental legacy results preserve native single-frame semantics.
   legacy=[];legacy_final=[];decoder.correct_ego_box_offset=False
   for b in range(bs):
    dd={k:[v[-1][b:b+1]] for k,v in outs[0].items() if k in ['classification','prediction']}
    mm={k:[v[-1][b:b+1]] for k,v in outs[2].items() if k in ['classification','prediction']}
    lp,lf=decoder.select(dd,mm,raw[b:b+1],positions[b:b+1],{'gt_ego_fut_cmd':data['gt_ego_fut_cmd'][b:b+1]});legacy.append(lp[0]);legacy_final.append(lf[0])
   decoder.correct_ego_box_offset=True;legacy=torch.stack(legacy);legacy_final=torch.stack(legacy_final)
   if native_checks<3:
    reference=decoder.decode(outs[0],outs[2],outs[3],data)
    for b in range(bs):assert torch.equal(reference[b]['final_planning'],final[b].cpu())
    native_checks+=1
   for b,scene in enumerate(group):
    if t>=len(plan['scene_indices'][scene]):continue
    index=int(item['index'][b]);token=item['token'].data[0][b];info=ds.data_infos[index];cmd=int(cmds[b]);assert token==info['token'] and info['scene_token']==scene
    assert abs(float(data['timestamp'][b])-info['timestamp']/1e6)<1e-6
    row={'token':token,'final_planning':final[b].cpu().numpy(),'legacy_final_planning':legacy_final[b].cpu().numpy(),'raw_logits':raw[b,cmd].cpu().numpy(),'post_logits':post[b,cmd].cpu().numpy(),'legacy_post_logits':legacy[b,cmd].cpu().numpy(),'planning':positions[b,cmd].cpu().numpy(),'GT_command':np.array(cmd),'timestamps':np.array(info['timestamp']),'indices':np.array(index)}
    buffers[scene].append(row);complete+=1
    smoke=OUT/'batch1_smoke/scene_outputs'/(scene+'.npz')
    if smoke.exists() and not args.calibration:
     with np.load(smoke) as ref:
      assert str(ref['sample_tokens'][t])==token
      parity.append({'sample_token':token,'scene_token':scene,'step':t,'candidate_max_abs_m':float(np.abs(row['planning']-ref['planning'][t]).max()),'raw_logit_max_abs':float(np.abs(row['raw_logits']-ref['raw_logits'][t]).max()),'final_point_max_L2_m':float(np.linalg.norm(row['final_planning']-ref['final_planning'][t],axis=-1).max()),'selected_mode_equal':bool(row['post_logits'].argmax()==ref['post_logits'][t].argmax())})
   if complete-last_progress>=200:progress();last_progress=complete
  flush();progress(True)


if __name__=='__main__':main()
