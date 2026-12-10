"""Freeze inputs and build an exporter by extending the audited native replay.

Only files below this directory are written. The original replay and model are
read unchanged. Run before export_native.py; generated exporter is also retained.
"""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PREVIOUS = OUT.parent / 'temporal_consistency/model_internal_consistency'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    from mmcv import Config
    prior = json.loads((PREVIOUS / 'protocol.json').read_text())
    plan = {key:prior[key] for key in ['annotation', 'checkpoints', 'scene_indices',
        'worker_scenes', 'worker_frames', 'n_frames', 'n_scenes', 'input_manifest']}
    cfg = Config.fromfile(str(PREVIOUS / 'runtime_config.py'))
    cfg.work_dir = str(OUT)
    cfg.data.test.work_dir = str(OUT)
    assert cfg.model.evo_cfg == dict(ENTROPY_THRESHOLD=.2,
        TOP_K_CAUSAL_AGENTS=10, PSEUDO_LABEL_THRESHOLD=.4, loss_weight=.5)
    cfg.dump(str(OUT / 'runtime_config.py'))
    plan.update(primary_cohort='All real same-scene next frames (no GT or dt validity filtering); scene-terminal copied-self frames separately',
        primary_method='oel only; all attention-selected queries, no three-model intersection',
        gt_association='Reuse reviewer_case_study.analyze.match: class-aware confidence-ordered greedy, strict center distance <2m; class ranges and num_lidar_pts>0. Current queries: native decoded top300 quality-score order, no extra confidence cutoff; next queries: all raw confidence>0.4 candidates, native quality-score order, no top300 truncation.',
        identity_sensitivity='Repeat identity verification at strict <1m with unchanged model matches; all counts including unverifiable reported',
        reliable_identity='A detection must be accepted by the evaluation matcher and have exactly one eligible same-class GT center inside the identity gate. Multiple feasible identities are unverifiable, not correct. Also report ordinary protocol precision without this conservative ambiguity exclusion.',
        hungarian='Same distance matrix and strict <2m gate; K dummy unmatched columns, cost 2m each; forbidden edges cost 1e6; unused detections cost zero; minimize total distance plus unmatched-source costs',
        bootstrap='10000 scene-cluster draws; seed 20261106; ratios of summed counts, fixed distance bins; paired draws',
        separation='Next-frame GT center of the current independently GT-associated agent versus nearest OTHER valid GT agent (all evaluated classes); unknown if current identity or valid next identity absent; infinity for no other agent',
        duplicate_definition='Primary: unique next detections with indegree>=2 / unique matched next detections. Also report excess assignments / all matched pairs, pairs incident on shared detections / all matched pairs, and frames with duplicates.',
        model_policy='Frozen eval FP16 checkpoint, real get_evo_loss called with read-only hook; no optimizer or GT agent inputs; not a historical train-mode replay',
        outputs_directory=str(OUT))
    (OUT / 'protocol.json').write_text(json.dumps(plan, indent=2))
    source = ROOT / 'projects/mmdet3d_plugin/models/sparsedrive.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SparseDrive')
    func = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_evo_loss')
    (OUT / 'get_evo_loss_source.txt').write_text(ast.get_source_segment(source.read_text(), func) + '\n')
    protected = [ROOT / 'work_dirs/oel_tr2.0_boston_8_2/results.pkl',
        Path(plan['checkpoints']['oel']), Path(plan['annotation']),
        ROOT / 'work_dirs/oel_tr2.0_boston_8_2/sparsedrive_small_stage2.py']
    protected += sorted(p for p in (ROOT / 'projects').rglob('*') if p.suffix in ('.py', '.sh'))
    protected += [PREVIOUS / 'replay_native.py', PREVIOUS / 'runtime_config.py',
                  PREVIOUS / 'protocol.json', OUT.parent / 'analyze.py']
    manifest = {str(p):dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns,
                            sha256=sha(p)) for p in dict.fromkeys(protected)}
    path = OUT / 'original_inputs_manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Protected inputs changed since first run'
    else:
        path.write_text(json.dumps(manifest, indent=2))
        (OUT / 'git_status_before.txt').write_text(subprocess.check_output(
            ['git', 'status', '--short'], cwd=ROOT, text=True))

    # Extend the previously validated exporter without changing its algorithm,
    # scene batching, temporal resets, random seed, or native-loss assertions.
    text = (PREVIOUS / 'replay_native.py').read_text()
    text = text.replace('CASE=OUT.parents[1];ROOT=CASE.parent', 'CASE=OUT.parent;ROOT=CASE.parent')
    text = text.replace("capture['det']=output[0];", "capture['det']=output[0];")
    marker = "frame_arrays.append({'dataset_index':np.array(j),"
    replacement = """frame_arrays.append({
     'current_xy':cpu(outs[0]['prediction'][-1][b,:,:2]),
     'current_labels':cpu(outs[0]['classification'][-1][b].argmax(-1)).astype(np.int16),
     'current_raw_confidence':cpu(outs[0]['classification'][-1][b].sigmoid().max(-1).values),
     'current_quality_score':cpu(outs[0]['classification'][-1][b].sigmoid().max(-1).values*outs[0]['quality'][-1][b,:,0].sigmoid()),
     'teacher_labels':cpu(capture['det']['classification'][-1][b].argmax(-1)).astype(np.int16),
     'teacher_quality_score':cpu(teacher_conf[b]*capture['det']['quality'][-1][b,:,0].sigmoid()),
     'dataset_index':np.array(j),"""
    assert marker in text
    text = text.replace(marker, replacement)
    text = text.replace("+'native-noGT-v1'", "+'matching-quality-noGT-v1'")
    text = text.replace("choices=['all','zeroshot','planning_only','oel'],default='all'",
                        "choices=['oel'],default='oel'")
    text = text.replace("for m in (['zeroshot','planning_only','oel'] if args.method=='all' else [args.method]):", "for m in [args.method]:")
    (OUT / 'export_native.py').write_text(text)
    print('Prepared native replay and protected-input hashes:', len(manifest), flush=True)


if __name__ == '__main__':
    main()
