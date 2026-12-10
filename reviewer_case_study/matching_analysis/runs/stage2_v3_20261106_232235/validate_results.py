"""Validate native replay, identity sources, statistics and input immutability."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir())
sys.path.insert(0, str(OUT))
from analyze_matching import load, pose, counts, add_ratios, METHODS
sys.path.insert(0, str(ROOT/'reviewer_case_study'))
from verify_gt import iter_array


def main():
    pairs = pd.read_csv(OUT / 'per_pair_matching_results.csv',low_memory=False)
    frames = pd.read_csv(OUT / 'per_frame_matching_results.csv')
    summary = pd.read_csv(OUT / 'matching_quality_summary.csv')
    main_pairs = pairs[pairs.scope == 'real_next_frame']
    main_frames = frames[frames.scope == 'real_next_frame']
    for _, row in summary.iterrows():
        method = row.strategy
        p = main_pairs[main_pairs.strategy == method]
        f = main_frames[main_frames.strategy == method]
        expected = add_ratios(counts(p, f))
        for key, value in expected.items():
            np.testing.assert_allclose(row[key], value, equal_nan=True, atol=1e-10)
        assert row.correct_count + row.incorrect_count + row.unverifiable_count == row.matched_count
        assert row.matched_count + row.unmatched_count == row.selected_count
        assert row.matchable_correct_count <= row.matchable_covered_count <= row.matchable_count
    for method in METHODS:
        p = main_pairs[main_pairs.strategy == method]
        used = p[p.matched]
        assert np.all(used.matching_residual_m < 2.)
        assert np.all(used.next_raw_confidence > .4)
        d = np.linalg.norm(used[['predicted_next_x','predicted_next_y']].to_numpy()
            - used[['next_detection_x','next_detection_y']].to_numpy(), axis=-1)
        np.testing.assert_allclose(d, used.matching_residual_m, rtol=2e-5, atol=1e-5)
        good, bad = p[p.correct], p[p.incorrect]
        assert np.all(good.current_gt_instance_token == good.next_gt_instance_token)
        assert np.all(bad.current_gt_instance_token != bad.next_gt_instance_token)
        assert not p[p.evaluable].current_identity_ambiguous.any()
        assert not p[p.evaluable].next_identity_ambiguous.any()
        if method == 'Hungarian':
            assert not used.duplicated(['sample_token','next_query_id']).any()
    index = ['scope','sample_token','source_rank']
    a, b = [pairs[pairs.strategy == m].set_index(index).sort_index() for m in METHODS]
    for key in ['current_query_id','predicted_next_x','predicted_next_y','selected_for_matching']:
        pd.testing.assert_series_equal(a[key], b[key], check_names=False)
    nnf, hf = [frames[frames.strategy == m].set_index('sample_token').sort_index() for m in METHODS]
    pd.testing.assert_series_equal(nnf.confident_detection_count, hf.confident_detection_count)
    plan = json.loads((OUT / 'protocol.json').read_text())
    assert len(nnf) == plan['n_frames'] == 3727
    assert len(nnf[nnf.scope == 'boundary_self_copy']) == plan['n_scenes'] == 94
    native_checks = []
    for worker in [0,1]:
        progress = json.loads((OUT / f'progress_v3_worker{worker}.json').read_text())
        assert progress['finished'] and progress['completed_frames'] == progress['total_frames']
        checks = json.loads((OUT / f'native_checks_v3_worker{worker}.json').read_text())
        assert len(checks) == progress['native_get_evo_calls']
        assert all(c['no_perception_motion_GT_passed'] and c['distinct_eval_teacher'] for c in checks)
        np.testing.assert_allclose([c['native_loss'] for c in checks], [c['recomputed_loss'] for c in checks], atol=1e-5, rtol=1e-5)
        native_checks.extend(checks)

    # Cross-check every GT identity actually used in the pair audit against the
    # original human annotations, rather than assuming converter index order.
    infos = sorted(load(plan['annotation'])['infos'], key=lambda i:i['timestamp'])
    by_token = {i['token']:i for i in infos}
    transforms = {t:np.linalg.inv(pose(i)) for t,i in by_token.items()}
    instances = json.loads((ROOT / 'data/nuscenes/v1.0-trainval/instance.json').read_text())
    wanted = {}
    one_method = pairs[pairs.strategy == METHODS[0]]
    for sample_col, id_col in [('sample_token','current_gt_instance_index'), ('next_sample_token','next_gt_instance_index')]:
        for token, iid in one_method[[sample_col,id_col]].dropna().drop_duplicates().itertuples(index=False, name=None):
            iid = int(iid)
            info = by_token[token]
            gi, = np.flatnonzero(np.asarray(info['instance_inds']) == iid)
            key = (token, instances[iid]['token'])
            wanted[key] = info['gt_boxes'][gi,:2]
    checked = 0
    max_error = 0.
    for annotation in iter_array(ROOT / 'data/nuscenes/v1.0-trainval/sample_annotation.json'):
        key = (annotation['sample_token'], annotation['instance_token'])
        if key not in wanted:
            continue
        center = (transforms[key[0]] @ np.r_[annotation['translation'],1])[:2]
        error = float(np.linalg.norm(center - wanted.pop(key)))
        assert error < 1e-3, (key,error)
        max_error = max(max_error,error)
        checked += 1
    assert not wanted, ('Missing original human annotations',len(wanted))

    manifest = json.loads((OUT / 'original_inputs_manifest.json').read_text())
    for name, record in manifest.items():
        path = Path(name)
        assert path.stat().st_size == record['bytes'] and path.stat().st_mtime_ns == record['mtime_ns']
        h = hashlib.sha256()
        with open(path,'rb') as stream:
            for block in iter(lambda:stream.read(8<<20),b''):
                h.update(block)
        assert h.hexdigest() == record['sha256'], path
    result = dict(status='passed', validation_frames=3727, validation_scenes=94,
        real_next_frame_pairs=len(main_frames)//2,
        pair_rows=len(pairs), native_batches_checked=len(native_checks),
        original_nearest_neighbor_verified_on_all_frames=True,
        GT_agents_passed_to_model=False, same_inputs_for_both_strategies=True,
        human_GT_identity_center_checks=checked, human_GT_max_center_difference_m=max_error,
        protected_original_files_unchanged=len(manifest),
        confidence_gate_strict=.4, distance_gate_strict_m=2.,
        empty_and_unverifiable_are_reported=True)
    (OUT / 'validation_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
