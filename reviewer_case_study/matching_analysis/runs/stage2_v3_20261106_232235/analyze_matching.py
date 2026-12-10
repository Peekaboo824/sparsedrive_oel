"""Offline identity audit of native OEL matching; GT never enters strategies.

Every source is retained, including unmatched/unverifiable sources. Boundary
frames are retained in a separate table. All comparisons use one OEL checkpoint.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir())
sys.path.insert(0, str(ROOT/'reviewer_case_study'))
from analyze import load, gt_agents, match, CLASSES, pose

METHODS = ['Nearest Neighbor', 'Hungarian']
BINS = ['0–2 m', '2–4 m', '4–8 m', '≥8 m']


def decoded_ids(raw_confidence, quality_score):
    """Reconstruct native decoder's query indices from THIS forward's scores.

    This is the verbatim torch topk/gather/sort sequence in SparseBox3DDecoder
    after class reduction. It does not run a detector or use another replay.
    CUDA is used when available to preserve the native kernel's tie handling.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    confidence = torch.as_tensor(raw_confidence, device=device)
    quality = torch.as_tensor(quality_score, device=device)
    _, ids = confidence.topk(300, dim=1, sorted=True)
    scores = torch.gather(quality, 1, ids)
    _, order = scores.sort(dim=1, descending=True)
    return torch.gather(ids, 1, order).cpu().numpy()


def strategies(distance, method):
    """No class, GT, identity, or separation information is accepted here."""
    k, n = distance.shape
    result = np.full(k, -1, dtype=int)
    if not n:
        return result
    if method == 'Nearest Neighbor':
        # Same independent argmin and strict gate as get_evo_loss. Allows reuse.
        for i in range(k):
            j = int(np.argmin(distance[i]))
            if distance[i, j] < 2.:
                result[i] = j
    elif method == 'Hungarian':
        # One private-capacity dummy per source; unused detections are free.
        # This is a min-cost partial assignment, not an ungated forced matching.
        cost = np.full((k, n + k), 2., dtype=np.float64)
        cost[:, :n] = np.where(distance < 2., distance, 1e6)
        rows, cols = linear_sum_assignment(cost)
        valid = cols < n
        result[rows[valid]] = cols[valid]
        assert np.all(distance[rows[valid], cols[valid]] < 2.)
    else:
        raise ValueError(method)
    return result


def identity_association(info, xy, labels, quality_scores, query_ids, threshold):
    """Native class-aware evaluation association, no extra score selection.

    Primary <2m reuses the existing case-study matcher verbatim. At <1m the
    same confidence order/range/GT mask is used with only the identity gate
    changed. Candidate inputs here are already frozen by the model.
    """
    q = np.asarray(query_ids)
    result = dict(boxes_3d=xy[q], labels_3d=labels[q], scores_3d=quality_scores[q])
    valid_gt, gt_labels = gt_agents(info)
    if threshold == 2.:
        _, mapping, _ = match(info, result, score_threshold=-np.inf)
    else:
        taken = set()
        mapping = {}
        for pi in sorted(range(len(q)), key=lambda i: (-quality_scores[q[i]], -i)):
            qi = q[pi]
            label = int(labels[qi])
            radius = 40 if label in [6, 7, 8] else 30 if label in [5, 9] else 50
            if np.linalg.norm(xy[qi]) >= radius:
                continue
            available = [g for g in valid_gt if g not in taken and gt_labels[g] == label]
            if not available:
                continue
            d = np.linalg.norm(info['gt_boxes'][available, :2] - xy[qi], axis=-1)
            pos = int(d.argmin())
            if d[pos] < threshold:
                gi = int(available[pos])
                taken.add(gi)
                mapping[gi] = (pi, float(d[pos]))
    associations = {}
    for gi, (pi, residual) in mapping.items():
        qi = int(q[pi])
        possible = valid_gt[gt_labels[valid_gt] == int(labels[qi])]
        n_possible = int((np.linalg.norm(info['gt_boxes'][possible, :2] - xy[qi], axis=-1) < threshold).sum())
        associations[qi] = dict(gt_index=gi, instance_index=int(info['instance_inds'][gi]),
            residual=residual, ambiguous=n_possible > 1, possible_gt_count=n_possible)
    return associations, valid_gt


def bin_for(value):
    if np.isnan(value):
        return 'Unknown'
    return BINS[int(np.searchsorted([2., 4., 8.], value, side='right'))]


def audit_scene(scene, indices, infos, threshold, instances):
    path = OUT / 'native_inference/v3' / (scene + '.npz')
    with np.load(path) as file:
        z = dict(file)
    assert z['dataset_index'].tolist() == indices
    assert z['sample_tokens'].tolist() == [infos[j]['token'] for j in indices]
    decoder_queries = decoded_ids(z['current_raw_confidence'], z['current_quality_score'])
    rows, frames = [], []
    for pos, j in enumerate(indices):
        info = infos[j]
        hasnext = j + 1 < len(infos) and infos[j + 1]['scene_token'] == scene
        nxt = infos[j + 1] if hasnext else info
        scope = 'real_next_frame' if hasnext else 'boundary_self_copy'
        gate = bool(z['entropy_gate'][pos])
        sources = z['top10_query_ids'][pos].astype(int)
        targets = np.flatnonzero(z['teacher_raw_confidence'][pos] > .4)
        pred = z['prediction_next_frame_xy'][pos]
        target_xy = z['teacher_xy'][pos, targets]
        # Reuse native float32 torch norms, including tie behavior among close
        # dense candidates. Both strategies receive this exact same matrix.
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        distances = torch.norm(torch.as_tensor(target_xy,device=device)[None]
            - torch.as_tensor(pred,device=device)[:,None],dim=-1).cpu().numpy()

        # Freeze both algorithms BEFORE consulting GT. Validate original outputs
        # directly against the saved calls to the unmodified native function.
        methods = {method: strategies(distances, method) for method in METHODS}
        native = methods['Nearest Neighbor']
        native_global = np.where(native >= 0, targets[np.maximum(native, 0)], -1) if len(targets) else np.full(10, -1)
        expected = np.where(z['spatial_valid'][pos], z['nearest_teacher_query_ids'][pos], -1)
        assert np.array_equal(native_global, expected), (info['token'], native_global, expected)
        assert int((native >= 0).sum()) * int(gate) == int(z['n_used'][pos])
        if len(targets):
            np.testing.assert_allclose(distances.min(-1), z['nearest_distance_m'][pos], rtol=2e-6, atol=1e-5)
        transform = (np.linalg.inv(pose(nxt)) @ pose(info)).astype(np.float32)
        np.testing.assert_allclose(transform, z['T_current_to_next'][pos], rtol=1e-5, atol=1e-5)

        # Native decoded top300: raw confidence top300 then quality sorting.
        # Use this forward only: independent FP16/flash-attention replays may
        # drift slightly and cannot supply missing fields for each other.
        current_ids = decoder_queries[pos]
        current, valid_current = identity_association(info, z['current_xy'][pos], z['current_labels'][pos],
            z['current_quality_score'][pos], current_ids, threshold)
        future, valid_next = identity_association(nxt, z['teacher_xy'][pos], z['teacher_labels'][pos],
            z['teacher_quality_score'][pos], targets, threshold)
        valid_next_by_id = {int(nxt['instance_inds'][g]): int(g) for g in valid_next}
        available_ids = {a['instance_index'] for a in future.values() if not a['ambiguous']}

        for method, assignment in methods.items():
            if not gate:
                assignment = np.full(10, -1)
            matched = assignment >= 0
            global_assignment = np.where(matched, targets[np.maximum(assignment, 0)], -1) if len(targets) else np.full(10, -1)
            uq, counts = np.unique(global_assignment[matched], return_counts=True)
            degree = dict(zip(uq.tolist(), counts.tolist()))
            frame = dict(strategy=method, scope=scope, sample_token=info['token'],
                next_sample_token=nxt['token'], scene_token=scene, dataset_index=j,
                dt_s=(nxt['timestamp'] - info['timestamp']) / 1e6,
                planning_entropy=float(z['planning_entropy'][pos]), entropy_gate=gate,
                attention_top_m_count=len(sources), selected_count=len(sources) * int(gate),
                confident_detection_count=len(targets), matched_count=int(matched.sum()),
                unique_matched_detections=len(uq), duplicate_detections=int((counts >= 2).sum()),
                duplicate_excess=int(np.maximum(counts - 1, 0).sum()),
                duplicate_incident_pairs=int(counts[counts >= 2].sum()),
                empty_match=int(gate and not matched.any()), no_candidates=int(gate and not len(targets)),
                teacher_timestamp_s=float(z['teacher_timestamp_s'][pos]),
                actual_next_timestamp_s=nxt['timestamp'] / 1e6)
            frames.append(frame)
            for rank, qi in enumerate(sources):
                tq = int(global_assignment[rank])
                ca = current.get(int(qi))
                ta = future.get(tq)
                current_known = ca is not None and not ca['ambiguous']
                target_known = ta is not None and not ta['ambiguous']
                evaluable = bool(matched[rank] and current_known and target_known)
                correct = bool(evaluable and ca['instance_index'] == ta['instance_index'])
                protocol_evaluable = bool(matched[rank] and ca is not None and ta is not None)
                protocol_correct = bool(protocol_evaluable and ca['instance_index'] == ta['instance_index'])
                iid = ca['instance_index'] if ca is not None else None
                gi_next = valid_next_by_id.get(iid)
                matchable = bool(current_known and gi_next is not None and iid in available_ids)
                separation = np.nan
                if current_known and gi_next is not None:
                    other = valid_next[valid_next != gi_next]
                    separation = float(np.linalg.norm(nxt['gt_boxes'][other, :2] - nxt['gt_boxes'][gi_next, :2], axis=-1).min()) if len(other) else np.inf
                reason = ('entropy_gated_out' if not gate else 'unmatched' if not matched[rank]
                    else 'correct' if correct else 'incorrect' if evaluable
                    else 'unverifiable_both' if not current_known and not target_known
                    else 'unverifiable_current' if not current_known else 'unverifiable_next')
                def token(a):
                    return instances[a['instance_index']]['token'] if a else ''
                rows.append(dict(strategy=method, scope=scope, sample_token=info['token'],
                    next_sample_token=nxt['token'], scene_token=scene, dataset_index=j,
                    source_rank=rank + 1, current_query_id=int(qi), next_query_id=tq,
                    selected_for_matching=gate, current_raw_confidence=float(z['current_raw_confidence'][pos, qi]),
                    current_class=CLASSES[int(z['current_labels'][pos, qi])],
                    current_x=float(z['current_xy'][pos, qi, 0]), current_y=float(z['current_xy'][pos, qi, 1]),
                    predicted_next_x=float(pred[rank, 0]), predicted_next_y=float(pred[rank, 1]),
                    next_detection_x=float(z['teacher_xy'][pos, tq, 0]) if tq >= 0 else np.nan,
                    next_detection_y=float(z['teacher_xy'][pos, tq, 1]) if tq >= 0 else np.nan,
                    next_raw_confidence=float(z['teacher_raw_confidence'][pos, tq]) if tq >= 0 else np.nan,
                    next_class=CLASSES[int(z['teacher_labels'][pos, tq])] if tq >= 0 else '',
                    matching_residual_m=float(distances[rank, assignment[rank]]) if matched[rank] else np.nan,
                    matched=bool(matched[rank]), evaluable=evaluable, correct=correct,
                    incorrect=evaluable and not correct, unverifiable=bool(matched[rank] and not evaluable),
                    validation_status=reason,
                    current_gt_instance_index=iid, current_gt_instance_token=token(ca),
                    next_gt_instance_index=ta['instance_index'] if ta else None,
                    next_gt_instance_token=token(ta),
                    current_gt_center_error_m=ca['residual'] if ca else np.nan,
                    next_gt_center_error_m=ta['residual'] if ta else np.nan,
                    current_identity_ambiguous=bool(ca and ca['ambiguous']),
                    next_identity_ambiguous=bool(ta and ta['ambiguous']),
                    protocol_evaluable=protocol_evaluable, protocol_correct=protocol_correct,
                    current_identity_reliable=current_known, persistent_valid_gt=bool(current_known and gi_next is not None),
                    matchable=matchable, matchable_covered=matchable and bool(matched[rank]),
                    matchable_correct=matchable and correct,
                    agent_separation_m=separation, separation_bin=bin_for(separation),
                    target_indegree=degree.get(tq, 0), shared_detection=degree.get(tq, 0) >= 2))
    return rows, frames


def counts(pairs, frames):
    p = pairs[pairs.selected_for_matching]
    used = p[p.matched]
    targets = used[['sample_token', 'next_query_id', 'target_indegree']].drop_duplicates()
    return dict(selected_count=len(p), matched_count=int(p.matched.sum()),
        evaluable_count=int(p.evaluable.sum()), correct_count=int(p.correct.sum()),
        incorrect_count=int(p.incorrect.sum()), unverifiable_count=int(p.unverifiable.sum()),
        unmatched_count=int((~p.matched).sum()),
        protocol_evaluable_count=int(p.protocol_evaluable.sum()), protocol_correct_count=int(p.protocol_correct.sum()),
        current_identity_reliable_count=int(p.current_identity_reliable.sum()),
        persistent_valid_gt_count=int(p.persistent_valid_gt.sum()),
        matchable_count=int(p.matchable.sum()), matchable_covered_count=int(p.matchable_covered.sum()),
        matchable_correct_count=int(p.matchable_correct.sum()),
        duplicate_detection_count=int((targets.target_indegree >= 2).sum()),
        unique_matched_detection_count=len(targets), duplicate_incident_pair_count=int(p.shared_detection.sum()),
        duplicate_excess_count=int(frames.duplicate_excess.sum()) if frames is not None else np.nan,
        total_frames=len(frames) if frames is not None else int(p.sample_token.nunique()),
        triggered_frames=int(frames.entropy_gate.sum()) if frames is not None else int(p.sample_token.nunique()),
        empty_frames=int(frames.empty_match.sum()) if frames is not None else np.nan,
        candidate_count=int(frames.confident_detection_count.sum()) if frames is not None else np.nan,
        scenes=int(p.scene_token.nunique()), evaluable_scenes=int(p[p.evaluable].scene_token.nunique()))


RATIOS = dict(precision=('correct_count', 'evaluable_count'),
    coverage=('matched_count', 'selected_count'),
    matchable_coverage=('matchable_covered_count', 'matchable_count'),
    matchable_correct_coverage=('matchable_correct_count', 'matchable_count'),
    identity_verification_rate=('evaluable_count', 'matched_count'),
    duplicate_rate=('duplicate_detection_count', 'unique_matched_detection_count'),
    duplicate_incident_pair_rate=('duplicate_incident_pair_count', 'matched_count'),
    empty_match_rate=('empty_frames', 'triggered_frames'),
    protocol_precision=('protocol_correct_count', 'protocol_evaluable_count'))


def add_ratios(row):
    for name, (numerator, denominator) in RATIOS.items():
        row[name + '_pct'] = 100 * row[numerator] / row[denominator] if row[denominator] else np.nan
    return row


def scene_bootstrap(pairs, frames, scene_names):
    per_scene = [counts(pairs[pairs.scene_token == scene],
        frames[frames.scene_token == scene] if frames is not None else None) for scene in scene_names]
    data = {key:np.array([row[key] for row in per_scene], dtype=float) for key in per_scene[0]}
    rng = np.random.RandomState(20261106)
    weights = rng.multinomial(len(scene_names), np.full(len(scene_names), 1 / len(scene_names)), size=10000)
    result = {}
    replicates = {}
    for name, (num, den) in RATIOS.items():
        n, d = weights @ data[num], weights @ data[den]
        values = np.divide(100 * n, d, out=np.full(len(n), np.nan), where=d > 0)
        replicates[name] = values
        finite = values[np.isfinite(values)]
        result[name + '_ci_low_pct'] = float(np.percentile(finite, 2.5)) if len(finite) else np.nan
        result[name + '_ci_high_pct'] = float(np.percentile(finite, 97.5)) if len(finite) else np.nan
        result[name + '_bootstrap_valid_draws'] = len(finite)
        if name in ['precision','protocol_precision','matchable_correct_coverage']:
            contributing = int((data[den] > 0).sum())
            nondegenerate = 0 < data[num].sum() < data[den].sum()
            result[name + '_bootstrap_percentile_low_pct'] = result[name + '_ci_low_pct']
            result[name + '_bootstrap_percentile_high_pct'] = result[name + '_ci_high_pct']
            if contributing < 10 or not nondegenerate:
                # A percentile bootstrap of all failures is [0,0]; this is not
                # evidence of zero uncertainty, especially with five scenes.
                result[name + '_ci_low_pct'] = np.nan
                result[name + '_ci_high_pct'] = np.nan
    return result, replicates


def summarize(pairs, frames, bootstrap=True):
    summary, robustness, comparisons = [], [], []
    all_replicates = {}
    precision_inference_ok = {}
    scenes = sorted(frames.scene_token.unique())
    for separation in ['All'] + BINS + ['Unknown']:
        reps = {}
        for method in METHODS:
            p = pairs[pairs.strategy == method]
            f = frames[frames.strategy == method]
            if separation != 'All':
                p = p[p.separation_bin == separation]
                f = None
            row = dict(strategy=method, separation_bin=separation, **add_ratios(counts(p, f)))
            row['precision_ci_supported_by_10_scenes'] = row['evaluable_scenes'] >= 10
            precision_inference_ok[(method,separation)] = row['evaluable_scenes'] >= 10 and 0 < row['correct_count'] < row['evaluable_count']
            if bootstrap:
                intervals, reps[method] = scene_bootstrap(p, f, scenes)
                row.update(intervals)
            (summary if separation == 'All' else robustness).append(row)
        all_replicates[separation] = reps
        if bootstrap:
            for metric in ['precision', 'coverage', 'matchable_coverage']:
                diff = reps['Hungarian'][metric] - reps['Nearest Neighbor'][metric]
                finite = diff[np.isfinite(diff)]
                comparisons.append(dict(comparison='Hungarian minus Nearest Neighbor', separation_bin=separation,
                    metric=metric, ci_low_pp=float(np.percentile(finite, 2.5)) if len(finite) else np.nan,
                    ci_high_pp=float(np.percentile(finite, 97.5)) if len(finite) else np.nan,
                    valid_draws=len(finite)))
    if bootstrap:
        for method in METHODS:
            for separation in BINS[:-1]:
                diff = all_replicates[separation][method]['precision'] - all_replicates[BINS[-1]][method]['precision']
                finite = diff[np.isfinite(diff)]
                comparisons.append(dict(comparison=method + ': bin minus ≥8 m', separation_bin=separation,
                    metric='precision', ci_low_pp=float(np.percentile(finite, 2.5)) if len(finite) else np.nan,
                    ci_high_pp=float(np.percentile(finite, 97.5)) if len(finite) else np.nan,
                    valid_draws=len(finite)))
        # Store the arithmetic but do not label degenerate/sparse precision
        # bootstrap draws as inferential 95% intervals.
        for row in comparisons:
            if row['metric'] == 'precision':
                row['bootstrap_percentile_low_pp'] = row['ci_low_pp']
                row['bootstrap_percentile_high_pp'] = row['ci_high_pp']
                if row['comparison'] == 'Hungarian minus Nearest Neighbor':
                    supported = all(precision_inference_ok[(m,row['separation_bin'])] for m in METHODS)
                else:
                    m = row['comparison'].split(': bin')[0]
                    supported = precision_inference_ok[(m,row['separation_bin'])] and precision_inference_ok[(m,BINS[-1])]
                if not supported:
                    row['ci_low_pp'] = np.nan
                    row['ci_high_pp'] = np.nan
                    row['uncertainty_status'] = 'Not estimable: sparse clusters and/or degenerate identity outcomes'
    return pd.DataFrame(summary), pd.DataFrame(robustness), pd.DataFrame(comparisons)


def benchmark(infos, plan):
    """Paired single-thread CPU matching, includes shared distance computation.

    Excludes inference, confidence filtering, GT and disk I/O. Each real frame
    has 3 warmups then 9 measured calls, alternating method order.
    """
    rows = []
    for scene, indices in plan['scene_indices'].items():
        with np.load(OUT / 'native_inference/v3' / (scene + '.npz')) as z:
            for pos, j in enumerate(indices):
                if j + 1 >= len(infos) or infos[j + 1]['scene_token'] != scene or not z['entropy_gate'][pos]:
                    continue
                p = z['prediction_next_frame_xy'][pos]
                t = z['teacher_xy'][pos, z['teacher_raw_confidence'][pos] > .4]
                times = {m:[] for m in METHODS}
                for repeat in range(12):
                    for method in (METHODS if repeat % 2 == 0 else METHODS[::-1]):
                        start = time.perf_counter_ns()
                        distance = np.linalg.norm(p[:, None] - t[None], axis=-1)
                        strategies(distance, method)
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        if repeat >= 3:
                            times[method].append(elapsed)
                for method in METHODS:
                    rows.append(dict(sample_token=infos[j]['token'], scene_token=scene, strategy=method,
                        selected_count=len(p), candidate_count=len(t), matching_time_ms=float(np.median(times[method]))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--identity-distance', type=float, default=2.)
    args = parser.parse_args()
    plan = json.loads((OUT / 'protocol.json').read_text())
    infos = sorted(load(plan['annotation'])['infos'], key=lambda i:i['timestamp'])
    instances = json.loads((ROOT / 'data/nuscenes/v1.0-trainval/instance.json').read_text())
    rows, frames = [], []
    for number, (scene, indices) in enumerate(plan['scene_indices'].items()):
        rr, ff = audit_scene(scene, indices, infos, args.identity_distance, instances)
        rows.extend(rr)
        frames.extend(ff)
        if number % 20 == 0:
            print('GT audited scenes', number + 1, '/', len(plan['scene_indices']), flush=True)
    pairs, frames = pd.DataFrame(rows), pd.DataFrame(frames)
    from nuscenes.utils.splits import create_splits_scenes
    scene_table = json.loads((ROOT / 'data/nuscenes/v1.0-trainval/scene.json').read_text())
    name_by_token = {s['token']:s['name'] for s in scene_table}
    official = set(create_splits_scenes()['val'])
    official_scenes = {s for s in plan['scene_indices'] if name_by_token[s] in official}
    pairs['official_split'] = np.where(pairs.scene_token.isin(official_scenes), 'val', 'train')
    frames['official_split'] = np.where(frames.scene_token.isin(official_scenes), 'val', 'train')
    main_pairs = pairs[pairs.scope == 'real_next_frame']
    main_frames = frames[frames.scope == 'real_next_frame']
    assert len(main_pairs) == (len(infos) - len(plan['scene_indices'])) * 10 * 2
    if args.identity_distance != 2.:
        summary, robustness, _ = summarize(main_pairs, main_frames, bootstrap=False)
        summary.to_csv(OUT / 'identity_gate_1m_summary.csv', index=False)
        robustness.to_csv(OUT / 'identity_gate_1m_robustness.csv', index=False)
        return
    pairs.to_csv(OUT / 'per_pair_matching_results.csv', index=False)
    frames.to_csv(OUT / 'per_frame_matching_results.csv', index=False)
    summary, robustness, comparisons = summarize(main_pairs, main_frames)
    times = benchmark(infos, plan)
    times.to_csv(OUT / 'matching_runtime_per_frame.csv', index=False)
    for idx, row in summary.iterrows():
        t = times[times.strategy == row.strategy].matching_time_ms
        summary.loc[idx, 'matching_time_ms'] = t.mean()
        summary.loc[idx, 'matching_time_median_ms'] = t.median()
        summary.loc[idx, 'matching_time_p95_ms'] = t.quantile(.95)
        summary.loc[idx, 'validation_frames'] = len(infos)
        summary.loc[idx, 'validation_scenes'] = len(plan['scene_indices'])
        summary.loc[idx, 'boundary_self_copy_frames_excluded'] = len(plan['scene_indices'])
        summary.loc[idx, 'frames_with_duplicates'] = int((main_frames[main_frames.strategy == row.strategy].duplicate_detections > 0).sum())
    summary.to_csv(OUT / 'matching_quality_summary.csv', index=False)
    robustness.to_csv(OUT / 'matching_robustness_by_distance.csv', index=False)
    comparisons.to_csv(OUT / 'paired_scene_bootstrap_differences.csv', index=False)
    osummary, orobustness, _ = summarize(main_pairs[main_pairs.scene_token.isin(official_scenes)],
        main_frames[main_frames.scene_token.isin(official_scenes)], bootstrap=False)
    osummary.to_csv(OUT / 'official_val_overlap_summary.csv', index=False)
    orobustness.to_csv(OUT / 'official_val_overlap_robustness.csv', index=False)
    (OUT / 'dataset_split_audit.json').write_text(json.dumps(dict(
        primary_cohort='Boston custom evaluation; all frames overlap Stage2-v3 checkpoint training; not independent validation',
        frames=len(infos), scenes=len(plan['scene_indices']),
        official_val_overlap_scenes=len(official_scenes),
        official_train_overlap_scenes=len(plan['scene_indices'])-len(official_scenes),
        official_val_overlap_frames=int(frames[frames.strategy == METHODS[0]].official_split.eq('val').sum()),
        official_val_scene_names=sorted(name_by_token[s] for s in official_scenes)), indent=2))
    bp, bf = pairs[pairs.scope == 'boundary_self_copy'], frames[frames.scope == 'boundary_self_copy']
    boundary, _, _ = summarize(bp, bf, bootstrap=False)
    boundary.to_csv(OUT / 'boundary_self_copy_summary.csv', index=False)
    regular_tokens = set(main_frames[(main_frames.dt_s > .4) & (main_frames.dt_s < .6)].sample_token)
    regular, _, _ = summarize(main_pairs[main_pairs.sample_token.isin(regular_tokens)],
        main_frames[main_frames.sample_token.isin(regular_tokens)], bootstrap=False)
    regular.to_csv(OUT / 'regular_dt_summary.csv', index=False)
    # Show the source-density distribution, including identity-unknown sources.
    main_pairs[main_pairs.strategy == METHODS[0]].groupby('separation_bin', sort=False).agg(
        selected=('selected_for_matching', 'sum'), evaluable=('evaluable', 'sum'),
        matched=('matched', 'sum'), scenes=('scene_token', 'nunique')).to_csv(OUT / 'separation_distribution.csv')
    print(summary[['strategy', 'precision_pct', 'coverage_pct', 'matchable_coverage_pct',
        'duplicate_rate_pct', 'empty_match_rate_pct', 'matching_time_ms']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
