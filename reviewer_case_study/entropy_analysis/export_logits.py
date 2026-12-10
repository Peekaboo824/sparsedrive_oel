"""Non-invasive forward hook exports PRE-rescore logits and SAME-forward final plans.

Runs native sequential test inference with the original config/checkpoint and FP16
wrapper. No training, no checkpoint writing, no changes to source files. Execute
one process per original DistributedSampler partition; each can use any free GPU.
"""
from common import *
import argparse
import functools
import os
import time
import numpy as np
import torch
import cv2
from torch.utils.data import DataLoader
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import wrap_fp16_model, load_checkpoint
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets.samplers.distributed_sampler import DistributedSampler

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--world-size', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='export')
    args = ap.parse_args()
    dest = OUT / ('%s_rank%d.npz' % (args.tag, args.rank))
    if dest.exists(): raise FileExistsError(dest)
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    torch.cuda.set_per_process_memory_fraction(.18, 0)
    set_random_seed(0, deterministic=True)
    cfg = Config.fromfile(str(CONFIG))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop('samples_per_gpu', None)
    cfg.data.test.work_dir = str(OUT)
    # Add only identity metadata. Tensor inputs and augmentation stay unchanged.
    for transform in cfg.data.test.pipeline:
        if transform['type'] == 'Collect':
            transform['meta_keys'] = list(transform['meta_keys']) + ['token']
    cfg.dump(str(OUT/('%s_effective_config_rank%d.py' % (args.tag,args.rank))))
    ds = build_dataset(cfg.data.test)
    sampler = DistributedSampler(ds, num_replicas=args.world_size, rank=args.rank, shuffle=False)
    indices = list(sampler)
    loader = DataLoader(ds, batch_size=1, sampler=indices, num_workers=2,
                        collate_fn=functools.partial(collate, samples_per_gpu=1), pin_memory=False)
    net = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16') is not None: wrap_fp16_model(net)
    load_checkpoint(net, str(CHECKPOINT), map_location='cpu', strict=True)
    net = net.cuda().eval()
    captured = {}
    def capture(module, inputs, outputs):
        data = inputs[1]
        logits = outputs[3]['classification'][-1].reshape(-1,3,6)
        command = data['gt_ego_fut_cmd'].argmax(-1)
        selected = logits[torch.arange(logits.shape[0], device=logits.device),command]
        probs = torch.softmax(selected, dim=-1)
        entropy = -(probs * torch.log(probs+1e-9)).sum(-1)
        captured.update(raw_logits=logits.detach().cpu().clone().numpy(),
                        command=command.detach().cpu().numpy(),
                        entropy=entropy.detach().cpu().numpy(),
                        token=data['img_metas'][0]['token'])
    handle = net.head.register_forward_hook(capture)
    model = MMDataParallel(net, device_ids=[0])
    rows = []
    start = time.time()
    with torch.no_grad():
        for pos, data in enumerate(loader):
            info = ds.data_infos[indices[pos]]
            captured.clear()
            result = model(return_loss=False, rescale=True, **data)[0]['img_bbox']
            assert captured['token'] == info['token']
            assert int(captured['command'][0]) == int(np.argmax(info['gt_ego_fut_cmd']))
            rows.append(dict(sample_token=info['token'], scene_token=info['scene_token'],
                             dataset_index=indices[pos], timestamp=info['timestamp'],
                             command=int(captured['command'][0]),
                             raw_logits=captured['raw_logits'][0],
                             planning_entropy=float(captured['entropy'][0]),
                             final_planning=result['final_planning'].numpy().copy(),
                             planning=result['planning'].numpy().copy(),
                             planning_score=result['planning_score'].numpy().copy(),
                             ego_anchor_queue=result['ego_anchor_queue'].numpy().copy()))
            if pos%100 == 0:
                print('rank',args.rank,'frames',pos+1,'/',len(indices),'seconds',round(time.time()-start,1),flush=True)
            if args.limit and len(rows)>=args.limit: break
    handle.remove()
    arrays = {k:np.asarray([r[k] for r in rows]) for k in rows[0] if k!='ego_anchor_queue'}
    # Ragged queues: keep their last 3 historical anchors as identity evidence.
    arrays['ego_anchor_tail'] = np.stack([np.pad(r['ego_anchor_queue'][0],((4-len(r['ego_anchor_queue'][0]),0),(0,0)),constant_values=np.nan) for r in rows])
    np.savez_compressed(dest, **arrays)
    write_json(dest.with_suffix('.json'), dict(n_frames=len(rows), rank=args.rank,
               sampler_world_size=args.world_size, seed=0, fp16=cfg.get('fp16') is not None,
               checkpoint=str(CHECKPOINT), config=str(CONFIG),
               use_rescore=net.head.motion_plan_head.planning_decoder.use_rescore,
               correct_ego_box_offset=net.head.motion_plan_head.planning_decoder.correct_ego_box_offset,
               method='read-only head forward hook; native model.forward and native decoder unchanged',
               cuda=torch.version.cuda, pytorch=torch.__version__, elapsed_s=time.time()-start))
    print('SAVED',dest,len(rows),flush=True)

if __name__ == '__main__': main()
