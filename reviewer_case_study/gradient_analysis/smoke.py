import os,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import *
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15,0)
cfg=config();print('CONFIG',cfg.optimizer,cfg.model.evo_cfg,flush=True)
train=dataset(cfg,'train');val=dataset(cfg,'val');print('DATASET',len(train),len(val),flush=True)
a={r['scene_token'] for r in train.data_infos};b={r['scene_token'] for r in val.data_infos};print('SCENE OVERLAP',len(a&b),flush=True)
net=model(cfg);net.train();reset_memory(net);data=batch(train,10)
seed();start=time.time();outs,features=forward(net,data)
loss=net.head.motion_plan_head.loss_planning(outs[3],data)
print('PLAN LOSS', {k:float(v) for k,v in loss.items()},flush=True)
evo=net.get_evo_loss(outs,data,features)['loss_evo'];print('EVO',float(evo),'time',time.time()-start,'peakMiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
evo.backward();print('GRAD',sum(p.grad is not None for p in net.parameters()),'peakMiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
(OUT/'smoke.json').write_text(json.dumps({'train_count':len(train),'val_count':len(val),'train_val_scene_overlap':len(a&b),'train_token':train.data_infos[10]['token'],'raw_evo':float(evo),'seconds':time.time()-start,'peak_mib':torch.cuda.max_memory_allocated()/2**20},indent=2))
