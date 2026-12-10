"""Inspect actual saved results and record protected file hashes before inference."""
from common import *
import gc
import numpy as np
import torch
from analyze import load

def main():
    assert not (OUT/'input_manifest.json').exists(), 'Use existing manifest; do not replace baseline'
    files = [RESULT, CHECKPOINT, ANNOTATIONS]
    files += sorted((ROOT/'projects').rglob('*.py'))
    files += sorted((ROOT/'tools').rglob('*.py'))
    files += sorted((ROOT/'scripts').glob('*.sh'))
    files += [p for p in CASE.rglob('*') if p.is_file() and OUT not in p.parents and p.suffix in ['.py', '.csv', '.json', '.md', '.pdf', '.png']]
    files += [ROOT/'draw_fig_standalone.py', ROOT/'draw_efficiency_fig.py']
    manifest = [record(p) for p in sorted(set(files))]
    write_json(OUT/'input_manifest.json', manifest)
    print('PROTECTED FILES', len(manifest), flush=True)
    data = load(RESULT)
    schemas = {}
    for item in data:
        r = item['img_bbox']
        key = '|'.join(sorted(r))
        schemas[key] = schemas.get(key, 0) + 1
    first = data[0]['img_bbox']
    audit = dict(result=record(RESULT), n_results=len(data), top_level_keys=list(data[0]),
                 schemas=schemas, first_result_shapes={k:dict(shape=list(v.shape), dtype=str(v.dtype)) for k,v in first.items() if hasattr(v,'shape')},
                 raw_planning_logits_saved=any('logit' in k for k in first),
                 planning_score_is='decoder.decode: cls.sigmoid() AFTER select/rescore; NOT trigger logits',
                 export_required=True,
                 trigger='sparsedrive.py get_evo_loss: last planning classification, reshape(3,6), gt command argmax, softmax, -sum(p*log(p+1e-9)), trigger iff H>0.2',
                 rejected_existing_cache='gradient_analysis/full_validation uses FP32, 2-frame warmup episodes, correct_ego_box_offset=False; incompatible with original FP16 sequential corrected-rescore evaluation')
    write_json(OUT/'saved_result_structure.json', audit)
    print(json.dumps(audit, indent=2), flush=True)

if __name__ == '__main__': main()
