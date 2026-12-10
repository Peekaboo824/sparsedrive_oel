"""Read actual checkpoint metadata; never alter weights or source."""
import ast
import hashlib
import json
from pathlib import Path
import torch
from mmcv import Config

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def main():
    checkpoint = ROOT/'work_dirs/oel_tr2.0_boston_8_2/latest.pth'
    ck = torch.load(checkpoint,map_location='cpu')
    meta = ck['meta']
    cfg = Config.fromstring(meta['config'],'.py')
    runtime = Config.fromfile(str(OUT/'runtime_config.py'))
    assert cfg.model.evo_cfg == runtime.model.evo_cfg
    assert cfg.class_names == runtime.class_names == ['car','truck','construction_vehicle',
        'bus','trailer','barrier','motorcycle','bicycle','pedestrian','traffic_cone']
    source = (ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py').read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='SparseDrive')
    fn = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_evo_loss')
    result = dict(checkpoint=str(checkpoint),checkpoint_epoch=meta.get('epoch'),
        checkpoint_iter=meta.get('iter'),actual_checkpoint_evo_cfg=dict(cfg.model.evo_cfg),
        runtime_evo_cfg_equal_to_checkpoint=True,class_order_equal=True,
        pytorch=torch.__version__,cuda=torch.version.cuda,fp16=dict(cfg.fp16),
        native_function_AST_sha256=hashlib.sha256(ast.dump(fn).encode()).hexdigest(),
        temporal_replay_seed=0)
    (OUT/'checkpoint_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
