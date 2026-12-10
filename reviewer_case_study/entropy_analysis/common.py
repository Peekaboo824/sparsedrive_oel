"""Read-only shared paths, hashing, and artifact writers for this experiment."""
import hashlib
import json
import csv
import sys
from pathlib import Path
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CASE = OUT.parent
RESULT = ROOT / 'work_dirs/zeroshot_singapore_stage2/eval_boston_20261031_102036_899202993/results.pkl'
CHECKPOINT = ROOT / 'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth'
CONFIG = ROOT / 'projects/configs/sparsedrive_small_stage2_zeroshot_rescore_fixed.py'
ANNOTATIONS = ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CASE))

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def record(p):
    p = Path(p)
    s = p.stat()
    return dict(path=str(p), size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=digest(p))

def write_json(p, value):
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def write_csv(p, rows):
    if not rows:
        raise ValueError('Refusing empty table: ' + str(p))
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
