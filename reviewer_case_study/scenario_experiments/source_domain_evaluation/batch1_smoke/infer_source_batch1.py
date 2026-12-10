#!/usr/bin/env python
"""Full sequential Singapore inference, scene-sharded and resumable.
Only native current-frame input preparation is used; unused next-image loading
is omitted after checking equality with the dataset's original __getitem__.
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
 parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,required=True);parser.add_argument('--memory-fraction',type=float,default=.06);args=parser.parse_args()
 torch.set_num_threads(1);cv2.setNumThreads(0);torch.cuda.set_per_process_memory_fraction(args.memory_fraction,0)
 random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
 cfg=Config.fromfile(str(OUT/'source_runtime_config.py'));plan=json.loads((OUT/'evaluation_plan.json').read_text());ds=build_dataset(cfg.data.test)
 assert len(ds)==plan['n_frames']
 for i in ds.data_infos:
  i['lidar_path']=resolve(i['lidar_path'])
  for cam in i['cams'].values():cam['data_path']=resolve(cam['data_path'])
 wrapped=CurrentFrame(ds);dest=OUT/'scene_outputs';dest.mkdir(exist_ok=True)
 signature=hashlib.sha256(((OUT/'source_runtime_config.py').read_text()+json.dumps(plan['input_manifest'],sort_keys=True)+'fp16-native-v1').encode()).hexdigest()
 scenes=plan['worker_scenes'][args.worker];todo=[];skipped=0
 for token in scenes:
  path=dest/(token+'.npz')
  if path.exists():
   z=dict(np.load(path));assert str(z['signature'])==signature and len(z['sample_tokens'])==len(plan['scene_indices'][token]);skipped+=len(z['sample_tokens'])
  else:todo.append(token)
 indices=[i for t in todo for i in plan['scene_indices'][t]]
 print('WORKER',args.worker,'frames',len(indices),'resumed',skipped,'scenes',len(todo),'physical GPU',os.environ.get('CUDA_VISIBLE_DEVICES'),flush=True)
 if not indices:return
 # Exact tensor equality with the original dataset getter on one real source frame.
 idx=indices[0];original=ds[idx];current=wrapped[idx]['native']
 for key in ['img','projection_mat','image_wh','timestamp','gt_ego_fut_cmd']:
  a=original[key].data if hasattr(original[key],'data') and not torch.is_tensor(original[key]) else original[key]
  b=current[key].data if hasattr(current[key],'data') and not torch.is_tensor(current[key]) else current[key]
  assert np.array_equal(np.asarray(a),np.asarray(b)),key
 net=build_detector(cfg.model);wrap_fp16_model(net)
 ck=torch.load(plan['checkpoint'],map_location='cpu');state=ck['state_dict'];net.load_state_dict(state,strict=True);del ck,state;gc.collect();net.cuda().eval()
 loader=DataLoader(Subset(wrapped,indices),batch_size=1,shuffle=False,num_workers=2,pin_memory=True,collate_fn=functools.partial(collate,samples_per_gpu=1),worker_init_fn=worker_init)
 current_scene=None;buffer=[];complete=skipped;start=time.time();native_checks=0
 def flush():
  if not buffer:return
  tokens=[r['token'] for r in buffer]
  expected=[ds.data_infos[i]['token'] for i in plan['scene_indices'][current_scene]]
  assert tokens==expected
  arrays={key:np.stack([r[key] for r in buffer]) for key in ['final_planning','legacy_final_planning','raw_logits','post_logits','legacy_post_logits','planning','GT_command','timestamps','indices']}
  arrays.update(sample_tokens=np.array(tokens),scene_token=np.array(current_scene),signature=np.array(signature))
  temp=dest/(current_scene+'.tmp.npz');np.savez_compressed(temp,**arrays);os.replace(temp,dest/(current_scene+'.npz'))
 with torch.no_grad():
  for item in loader:
   index=int(item['index'][0]);token=item['token'].data[0][0];info=ds.data_infos[index];assert token==info['token']
   if info['scene_token']!=current_scene:
    flush();current_scene=info['scene_token'];buffer=[];reset(net)
   data=scatter(item['native'],[0])[0];assert abs(float(data['timestamp'][0])-info['timestamp']/1e6)<1e-6
   features=net.extract_feat(data['img']);outs=net.head(features,data)
   raw=outs[3]['classification'][-1].reshape(1,3,6);positions=outs[3]['prediction'][-1].reshape(1,3,6,6,2).cumsum(-2);cmd=int(data['gt_ego_fut_cmd'].argmax())
   decoder=net.head.motion_plan_head.planning_decoder;assert decoder.use_rescore and decoder.correct_ego_box_offset
   post,final=decoder.select(outs[0],outs[2],raw,positions,data)
   decoder.correct_ego_box_offset=False
   legacy,legacy_final=decoder.select(outs[0],outs[2],raw,positions,data)
   decoder.correct_ego_box_offset=True
   if native_checks<3:
    reference=decoder.decode(outs[0],outs[2],outs[3],data)[0]
    assert torch.equal(reference['final_planning'],final[0].cpu());native_checks+=1
   buffer.append({'token':token,'final_planning':final[0].cpu().numpy(),'legacy_final_planning':legacy_final[0].cpu().numpy(),
                  'raw_logits':raw[0,cmd].cpu().numpy(),'post_logits':post[0,cmd].cpu().numpy(),'legacy_post_logits':legacy[0,cmd].cpu().numpy(),
                  'planning':positions[0,cmd].cpu().numpy(),'GT_command':np.array(cmd),'timestamps':np.array(info['timestamp']),'indices':np.array(index)})
   complete+=1
   if (complete-skipped)%100==0:
    elapsed=time.time()-start
    progress={'worker':args.worker,'completed_frames':complete,'total_frames':plan['worker_frame_counts'][args.worker],
              'new_frames':complete-skipped,'elapsed_s':elapsed,'frames_per_s':(complete-skipped)/elapsed,'native_decode_equality_checks':native_checks,
              'peak_cuda_allocated_MiB':torch.cuda.max_memory_allocated()/2**20}
    (OUT/('progress_worker'+str(args.worker)+'.json')).write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
  flush()
 progress={'worker':args.worker,'completed_frames':complete,'total_frames':plan['worker_frame_counts'][args.worker],'elapsed_s':time.time()-start,
           'native_decode_equality_checks':native_checks,'native_input_pipeline_equal':True,'finished':True,'peak_cuda_allocated_MiB':torch.cuda.max_memory_allocated()/2**20}
 (OUT/('progress_worker'+str(args.worker)+'.json')).write_text(json.dumps(progress,indent=2));print('SOURCE WORKER COMPLETE',json.dumps(progress),flush=True)


if __name__=='__main__':main()
