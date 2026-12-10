"""Prepare Singapore official-val cohort; explicitly audit checkpoint train overlap."""
import sys, pickle, collections, copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT, CHECKPOINT, record, write_json
from mmcv import Config
import numpy as np

def main():
    source=ROOT/'data/infos/nuscenes_infos_val.pkl'
    train=ROOT/'data/infos/custom_split_v2/nuscenes_boston_sg_split_infos_train.pkl'
    official=pickle.load(open(source,'rb'))
    infos=[i for i in official['infos'] if i['map_location'].startswith('singapore-')]
    training=pickle.load(open(train,'rb'))['infos']
    train_tokens={i['token'] for i in training};train_scenes={i['scene_token'] for i in training}
    assert len(infos)==2929 and len({i['token'] for i in infos})==2929
    assert all(i['token'] in train_tokens for i in infos)
    assert all(Path(c['data_path']).exists() for i in infos for c in i['cams'].values())
    dest=HERE/'singapore_official_val.pkl'
    if dest.exists(): raise FileExistsError(dest)
    with open(dest,'wb') as f:pickle.dump(dict(infos=infos,metadata=official['metadata']),f)
    original=HERE.parent/'export_effective_config_rank0.py'
    cfg=Config.fromfile(str(original))
    # Exporter adds token itself; prevent duplicate identity keys in saved config.
    for t in cfg.data.test.pipeline:
        if t['type']=='Collect':t['meta_keys']=[k for k in t['meta_keys'] if k!='token']
    cfg.data.test.ann_file=str(dest)
    cfg.data.test.eval_config.ann_file=str(dest)
    cfg.data.test.work_dir=str(HERE)
    cfg.dump(str(HERE/'singapore_config.py'))
    inputs=[source,train,CHECKPOINT,original,HERE.parent/'export_logits.py',HERE.parent/'per_sample_metrics_unbinned.csv',ROOT/'projects/mmdet3d_plugin/datasets/evaluation/planning/planning_eval.py']
    manifest=[record(p) for p in inputs]
    assert next(x for x in manifest if x['path']==str(CHECKPOINT))['sha256']=='c78a9215aabd429f68e96ef664e41fada78543d533efb93a35abb118e5b6e59a'
    write_json(HERE/'input_manifest.json',manifest)
    audit=dict(region='Singapore',selection='All Singapore frames in official nuscenes_infos_val.pkl',n_input=len(infos),n_scenes=len({i['scene_token'] for i in infos}),n_complete_GT=sum(bool(np.asarray(i['gt_ego_fut_masks']).all()) for i in infos),locations=dict(collections.Counter(i['map_location'] for i in infos)),n_overlap_checkpoint_training_tokens=sum(i['token'] in train_tokens for i in infos),n_overlap_checkpoint_training_scenes=len({i['scene_token'] for i in infos}&train_scenes),limitation='ALL Singapore frames overlap checkpoint training. Official val naming does not imply held-out evaluation for this custom-trained checkpoint.',Boston='Existing 3727-frame Boston cohort; reuse original same-forward exports and native metrics without modifying them.')
    write_json(HERE/'cohort_audit.json',audit)
    print(audit,flush=True)
if __name__=='__main__':main()
