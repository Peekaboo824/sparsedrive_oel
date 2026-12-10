"""Evaluate same-forward Singapore trajectories using unchanged native PlanningMetric."""
import sys, csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT, write_json, write_csv
from evaluate_per_sample import trigger_reference
import numpy as np
import torch
from mmcv import Config
from mmdet.datasets import build_dataset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.datasets.evaluation.planning.planning_eval import PlanningMetric

def main():
    torch.set_num_threads(1)
    parts=[dict(np.load(HERE/('export_rank%d.npz'%rank))) for rank in [0,1]]
    data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tokens=data['sample_token'].tolist()
    assert len(tokens)==len(set(tokens))==2929
    assert data['raw_logits'].shape==(2929,3,6)
    assert all(np.isfinite(data[k]).all() for k in ['raw_logits','final_planning','planning_entropy'])
    cfg=Config.fromfile(str(HERE/'singapore_config.py'))
    ds=build_dataset(cfg.data.test.eval_config)
    infos={i['token']:(j,i) for j,i in enumerate(ds.data_infos)}
    assert set(tokens)==set(infos) and len(infos)==len(ds.data_infos)
    metric=PlanningMetric(); rows=[];excluded=[];kept=[];l2=[];col=[];gts=[];max_ref=0.;max_f64=0.
    for n,t in enumerate(tokens):
        index,info=infos[t]; cmd=int(np.argmax(info['gt_ego_fut_cmd']))
        assert int(data['dataset_index'][n])==index
        assert data['scene_token'][n]==info['scene_token'] and int(data['timestamp'][n])==info['timestamp']
        assert cmd==int(data['command'][n])
        assert np.any(np.all(data['planning'][n,cmd]==data['final_planning'][n],axis=(1,2)))
        h=float(data['planning_entropy'][n]);ref=trigger_reference(data['raw_logits'][n],cmd)
        max_ref=max(max_ref,abs(h-ref)); assert abs(h-ref)<2e-6
        scores=data['raw_logits'][n,cmd].astype('float64');p=np.exp(scores-scores.max());p/=p.sum()
        max_f64=max(max_f64,abs(h-float(-(p*np.log(p+1e-9)).sum())))
        if not np.asarray(info['gt_ego_fut_masks']).all():
            excluded.append(dict(sample_token=t,scene_token=info['scene_token'],region='Singapore',reason='incomplete_3s_GT',planning_entropy=h));continue
        gt=torch.tensor(info['gt_ego_fut_trajs']).cumsum(0).unsqueeze(0)
        pred=torch.tensor(data['final_planning'][n]).unsqueeze(0)
        futures=[torch.tensor(np.asarray(b)).unsqueeze(0) for b in ds.get_ann_info(index)['fut_boxes']]
        assert len(futures)==6 and torch.isfinite(gt).all() and all(torch.isfinite(b).all() for b in futures)
        metric.reset();metric.update(pred.clone(),gt.clone(),torch.ones_like(gt),futures)
        value=metric.compute();errors=value['L2'].numpy();collision=value['obj_box_col'].numpy()
        avg=lambda a:float(np.mean([a[:k].mean() for k in [2,4,6]]))
        row=dict(sample_token=t,scene_token=info['scene_token'],region='Singapore',map_location=info['map_location'],dataset_index=index,timestamp=int(info['timestamp']),planning_entropy=h,avg_planning_l2=avg(errors),avg_collision=avg(collision),avg_collision_pct=100*avg(collision),whether_triggered=h>.2,command=cmd,overlap_checkpoint_training=True)
        for s in [1,2,3]:row['planning_l2_%ds'%s]=float(errors[:s*2].mean());row['collision_%ds'%s]=float(collision[:s*2].mean())
        for k,score in enumerate(data['raw_logits'][n,cmd]):row['raw_logit_%d'%k]=float(score)
        rows.append(row);kept.append(n);l2.append(errors);col.append(collision);gts.append(gt.numpy()[0])
        if n%200==0:print('Singapore native metric',n,'/',len(tokens),flush=True)
    assert len(rows)+len(excluded)==2929
    write_csv(HERE/'singapore_per_sample_metrics.csv',rows);write_csv(HERE/'singapore_excluded_samples.csv',excluded)
    cache={k:data[k][kept] for k in data};cache.update(l2_per_step=np.array(l2),collision_per_step=np.array(col),gt_planning=np.array(gts))
    np.savez_compressed(HERE/'singapore_aligned_native_metrics.npz',**cache)
    # Reuse exactly the previously audited Boston same-forward metrics.
    boston=list(csv.DictReader(open(HERE.parent/'per_sample_metrics_unbinned.csv')))
    train=__import__('pickle').load(open(ROOT/'data/infos/custom_split_v2/nuscenes_boston_sg_split_infos_train.pkl','rb'))['infos']
    train_tokens={i['token'] for i in train}
    for r in boston:
        r.update(region='Boston',map_location='boston-seaport',overlap_checkpoint_training=r['sample_token'] in train_tokens)
    assert len(boston)==3163 and not any(r['overlap_checkpoint_training'] for r in boston)
    combined=rows+boston
    assert len({r['sample_token'] for r in combined})==len(combined)
    write_csv(HERE/'combined_per_sample_metrics.csv',combined)
    audit=dict(n_input=2929,n_valid=len(rows),n_excluded=len(excluded),n_valid_scenes=len({r['scene_token'] for r in rows}),n_Boston_valid=len(boston),n_combined_valid=len(combined),trigger_AST_max_abs_error=max_ref,entropy_float64_max_abs_error=max_f64,all_input_trigger_fraction=float((data['planning_entropy']>.2).mean()),same_forward_entropy_and_trajectory=True,n_missing_or_duplicate_tokens=0)
    write_json(HERE/'evaluation_audit.json',audit);print(audit,flush=True)
if __name__=='__main__':main()
