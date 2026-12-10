"""Independent real-model diagnostic runtime; never edits source configurations."""
import copy,csv,hashlib,json,os,random,sys
from pathlib import Path
import numpy as np
import torch
import mmcv
from mmcv.parallel import collate,scatter
from mmdet.models import build_detector
from mmdet.datasets import build_dataset
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;CASE=OUT.parent
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
import projects.mmdet3d_plugin
SEED=3407
CHECKPOINT=ROOT/'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth'


def seed(value=SEED):
    random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def csvwrite(name,rows):
    if not rows:return
    with open(OUT/name,'w') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)


def cpu(x):
    if torch.is_tensor(x):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(cpu(v) for v in x)
    return x


def resolve_sensor(path):
    path=str(path)
    if Path(path).is_file():return str(Path(path).resolve())
    for part in ['samples/','sweeps/']:
        if part in path:
            candidate=ROOT/'data/nuscenes'/part/path.split(part,1)[1]
            if candidate.is_file():return str(candidate.resolve())
    raise FileNotFoundError(path)


def config():
    metadata=json.loads((CASE/'checkpoint_metadata.json').read_text())
    cfg=mmcv.Config.fromstring(metadata['oel']['config'],'.py')
    def fix(value):
        if isinstance(value,dict):return {k:fix(v) for k,v in value.items()}
        if isinstance(value,list):return [fix(v) for v in value]
        if isinstance(value,tuple):return tuple(fix(v) for v in value)
        if isinstance(value,str) and value.endswith('.npy'):
            suffix=value.split('/data/',1)[-1] if '/data/' in value else value.removeprefix('data/') if hasattr(value,'removeprefix') else value[5:] if value.startswith('data/') else value
            path=ROOT/'data'/suffix
            if not path.is_file():raise FileNotFoundError(value)
            return str(path)
        return value
    cfg=mmcv.Config(fix(cfg.to_dict()))
    cfg.model.img_backbone.pretrained=None
    for split in ['train','val','test']:
        cfg.data[split].data_root=str(ROOT/'data/nuscenes')
        cfg.data[split].ann_file=str(ROOT/'data/infos/custom_split_boston'/('nuscenes_boston_infos_train.pkl' if split=='train' else 'nuscenes_boston_infos_val.pkl'))
        if 'eval_config' in cfg.data[split]:
            cfg.data[split].eval_config.data_root=str(ROOT/'data/nuscenes')
            cfg.data[split].eval_config.ann_file=cfg.data[split].ann_file
    cfg.load_from=str(CHECKPOINT)
    cfg.dump(str(OUT/'effective_runtime_config.py'))
    return cfg


def dataset(cfg,split):
    ds=build_dataset(cfg.data[split])
    for info in ds.data_infos:
        info['lidar_path']=resolve_sensor(info['lidar_path'])
        for cam in info['cams'].values():cam['data_path']=resolve_sensor(cam['data_path'])
    return ds


def batch(ds,index,on_gpu=True):
    seed(SEED+int(index))
    value=collate([ds[int(index)]],samples_per_gpu=1)
    if on_gpu:value=scatter(value,[0])[0]
    return value


def model(cfg):
    seed();net=build_detector(cfg.model)
    ck=torch.load(CHECKPOINT,map_location='cpu')
    state={k.removeprefix('module.') if hasattr(k,'removeprefix') else k[7:] if k.startswith('module.') else k:v for k,v in ck['state_dict'].items()}
    missing=net.load_state_dict(state,strict=True)
    print('CHECKPOINT LOADED',CHECKPOINT,'strict=True',missing,flush=True)
    del ck,state
    return net.cuda()


def reset_memory(net):
    for head in [net.head.det_head,net.head.map_head]:
        head.instance_bank.reset()
        if getattr(head,'sampler',None) is not None and hasattr(head.sampler,'dn_metas'):head.sampler.dn_metas=None
    net.head.motion_plan_head.instance_queue.reset()


def forward(net,data):
    features=net.extract_feat(data['img'],False,data)
    return net.head(features,data),features
