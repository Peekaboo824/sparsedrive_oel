#!/usr/bin/env python
"""Evaluate saved planning candidates and mode selection on fixed road labels.
Writes only this independent directory; does not rerun or alter any model.
"""
import csv
import gc
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
SCENARIO = OUT.parent
CASE = SCENARIO.parent
ROOT = CASE.parent
sys.path.insert(0, str(CASE))
sys.dont_write_bytecode = True
torch.set_num_threads(1)
from analyze import load, PATHS
METHODS = ['zeroshot', 'planning_only', 'oel']
CATEGORIES = ['All', 'Straight', 'Curved', 'Intersection']
TOL = 1e-6


def readcsv(path):
    return list(csv.DictReader(open(path)))


def writecsv(name, rows):
    if not rows:
        return
    with open(OUT / name, 'w') as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cluster_ci(values, scenes):
    scenes = np.asarray(scenes)
    _, ids = np.unique(scenes, return_inverse=True)
    n = ids.max() + 1
    if n < 2:
        return [None, None]
    sums = np.bincount(ids, weights=values)
    counts = np.bincount(ids)
    rng = np.random.RandomState(0)
    draws = rng.randint(0, n, (1000, n))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def anchor_alignment():
    paths = {
        'zeroshot': ROOT / 'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth',
        'planning_only': ROOT / 'work_dirs/e2e_without_detection_and_prediction_gt/latest.pth',
        'oel': ROOT / 'work_dirs/oel_tr2.0_boston_8_2/latest.pth',
    }
    original = {r['path']: r for r in json.loads((CASE / 'input_manifest.json').read_text())}
    result, arrays = {}, []
    for m, path in paths.items():
        meta = original[str(path)]
        assert (path.stat().st_size, path.stat().st_mtime_ns) == (meta['bytes'], meta['mtime_ns'])
        print('Read fixed plan anchors:', m, flush=True)
        ck = torch.load(path, map_location='cpu')
        anchor = ck['state_dict']['head.motion_plan_head.plan_anchor'].detach().cpu().numpy().copy()
        result[m] = {'checkpoint': str(path), 'checkpoint_bytes': path.stat().st_size,
                     'checkpoint_mtime_ns': path.stat().st_mtime_ns, 'shape': list(anchor.shape),
                     'anchor_bytes_sha256': hashlib.sha256(anchor.tobytes()).hexdigest()}
        arrays.append(anchor)
        del ck; gc.collect()
    assert all(np.array_equal(arrays[0], a) for a in arrays[1:])
    result['all_three_fixed_anchor_arrays_identical'] = True
    result['scope'] = 'Mode indices use identical fixed anchors; only saved output indices are interchanged, no feature/attention/learned-head intervention.'
    (OUT / 'anchor_alignment.json').write_text(json.dumps(result, indent=2))
    return result


def main():
    labels = readcsv(SCENARIO / 'scenario_labels.csv')
    assert len(labels) == 3159 and set(r['scenario'] for r in labels) == set(CATEGORIES[1:])
    tokens = [r['sample_token'] for r in labels]
    byplan = {r['sample_token']: r for r in readcsv(SCENARIO / 'per_frame_planning.csv')}
    infos = load(ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos']
    byinfo = {r['token']: r for r in infos}
    gt = np.stack([byinfo[t]['gt_ego_fut_trajs'].cumsum(0) for t in tokens])
    commands = np.array([byinfo[t]['gt_ego_fut_cmd'].argmax() for t in tokens])
    scenario = np.array([r['scenario'] for r in labels])
    scenes = np.array([r['scene_token'] for r in labels])
    all_rows, mode_rows = [], []
    trajectories, all_scores, all_errors, all_selected = [], [], [], []
    source_stats = {}
    lower, upper = np.triu_indices(6, 1)
    for m in METHODS:
        print('Read saved planning outputs:', m, flush=True)
        data = load(CASE / (m + '_compact_v3.pkl'))
        signature = data['input_signature']
        assert signature['result_bytes'] == PATHS[m].stat().st_size
        assert signature['result_mtime_ns'] == PATHS[m].stat().st_mtime_ns
        assert len(set(tokens) - set(data['samples'])) == 0
        plans = np.stack([data['samples'][t]['planning'][commands[j]] for j, t in enumerate(tokens)])
        scores = np.stack([data['samples'][t]['planning_score'][commands[j]] for j, t in enumerate(tokens)])
        final = np.stack([data['samples'][t]['final_planning'] for t in tokens])
        assert plans.shape == (3159, 6, 6, 2) and scores.shape == (3159, 6)
        assert np.isfinite(plans).all() and np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
        # Planning arrays are already cumulative metric positions, as in native decode().
        point_errors = np.linalg.norm(plans - gt[:, None], axis=-1)
        errors = np.stack([point_errors[..., :k].mean(-1) for k in [2, 4, 6]], axis=-1).astype(np.float64).mean(-1)
        distance = np.max(np.abs(plans - final[:, None]), axis=(2, 3))
        matches = distance < TOL
        assert matches.any(1).all()
        selected = distance.argmin(1)
        score_argmax = scores.argmax(1)
        # Prefer the score argmax among exactly duplicated final candidates when identifiable.
        selected = np.where(matches[np.arange(len(tokens)), score_argmax], score_argmax, selected)
        selected_e = errors[np.arange(len(tokens)), selected]
        oracle = errors.min(1)
        for j, t in enumerate(tokens):
            assert abs(selected_e[j] - float(byplan[t][m + '_Avg_L2_m'])) < 1e-6
        source_stats[m] = {
            'n_frames': len(tokens), 'planning_shape': list(plans.shape),
            'scores_shape': list(scores.shape), 'saved_argmax_disagrees_with_final': int((score_argmax != selected).sum()),
            'final_has_multiple_identical_candidate_matches': int((matches.sum(1) > 1).sum()),
            'input_signature': signature,
        }
        for j, t in enumerate(tokens):
            e, score, choice = errors[j], scores[j], int(selected[j])
            best = int(e.argmin())
            d_e, d_s = e[lower] - e[upper], score[lower] - score[upper]
            informative = np.abs(d_e) > TOL
            credits = ((d_e * d_s) < 0).astype(float) + .5 * (d_s == 0)
            pair_accuracy = float(credits[informative].mean() * 100) if informative.any() else None
            endpoint_diversity = float(np.linalg.norm(plans[j, lower, -1] - plans[j, upper, -1], axis=-1).mean())
            row = {
                'sample_token': t, 'scene_token': scenes[j], 'scenario': scenario[j], 'method': m,
                'GT_command_index': int(commands[j]), 'n_modes': 6,
                'selected_mode': choice, 'saved_score_argmax_mode': int(score_argmax[j]),
                'oracle_mode': best, 'selected_Avg_L2_m': float(selected_e[j]),
                'oracle_Avg_L2_m': float(oracle[j]), 'selection_regret_m': float(selected_e[j] - oracle[j]),
                'oracle_hit_pct': float(selected_e[j] <= oracle[j] + TOL) * 100,
                'within_oracle_0p1m_pct': float(selected_e[j] <= oracle[j] + .1) * 100,
                'selected_GT_error_rank': int(1 + (e < selected_e[j] - TOL).sum()),
                'oracle_mode_postscore_rank': int(1 + (score > score[best]).sum()),
                'oracle_score_is_zero_pct': float(score[best] == 0) * 100,
                'n_zero_score_modes': int((score == 0).sum()),
                'has_zero_score_mode_pct': float((score == 0).any()) * 100,
                'selected_post_rescore_sigmoid_score': float(score[choice]),
                'pairwise_score_order_accuracy_pct': pair_accuracy,
                'n_GT_distinguishable_mode_pairs': int(informative.sum()),
                'n_postscore_ties_among_GT_distinguishable_pairs': int(((d_s == 0) & informative).sum()),
                'mean_candidate_Avg_L2_m': float(e.mean()),
                'candidate_endpoint_diversity_m': endpoint_diversity,
                'n_oracle_tied_modes': int((e <= oracle[j] + TOL).sum()),
                'selected_Avg_Collision_pct': float(byplan[t][m + '_Avg_Collision_pct']),
                'road_geometry_low_support': labels[j]['road_geometry_low_support'],
            }
            all_rows.append(row)
            for k in range(6):
                mode_rows.append({'sample_token': t, 'scene_token': scenes[j], 'scenario': scenario[j],
                                  'method': m, 'mode': k, 'post_rescore_sigmoid_score': float(score[k]),
                                  'Avg_L2_m': float(e[k]), 'L2_1s_m': float(point_errors[j, k, :2].mean()),
                                  'L2_2s_m': float(point_errors[j, k, :4].mean()), 'L2_3s_m': float(point_errors[j, k].mean()),
                                  'selected': k == choice, 'oracle_within_1um': bool(e[k] <= oracle[j] + TOL)})
        trajectories.append(plans); all_scores.append(scores); all_errors.append(errors); all_selected.append(selected)
        del data; gc.collect()
    plans = np.stack(trajectories); scores = np.stack(all_scores); errors = np.stack(all_errors); selected = np.stack(all_selected)
    np.savez_compressed(OUT / 'aligned_mode_outputs.npz', methods=np.array(METHODS), sample_tokens=np.array(tokens),
                        scenes=scenes, scenarios=scenario, GT=gt, commands=commands, planning=plans,
                        post_rescore_scores=scores, errors=errors, selected=selected)
    writecsv('per_frame_mode_metrics.csv', all_rows)
    writecsv('per_candidate_metrics.csv', mode_rows)
    grouped = []
    keys = ['selected_Avg_L2_m', 'oracle_Avg_L2_m', 'selection_regret_m', 'oracle_hit_pct',
            'within_oracle_0p1m_pct', 'selected_GT_error_rank', 'oracle_mode_postscore_rank',
            'oracle_score_is_zero_pct', 'n_zero_score_modes', 'has_zero_score_mode_pct',
            'pairwise_score_order_accuracy_pct', 'mean_candidate_Avg_L2_m',
            'candidate_endpoint_diversity_m', 'n_oracle_tied_modes', 'selected_Avg_Collision_pct']
    for cat in CATEGORIES:
        for m in METHODS:
            rows = [r for r in all_rows if r['method'] == m and (cat == 'All' or r['scenario'] == cat)]
            row = {'scenario': cat, 'method': m, 'n_frames': len(rows), 'n_scenes': len({r['scene_token'] for r in rows})}
            for key in keys:
                vals = [r[key] for r in rows if r[key] is not None]
                row[key] = float(np.mean(vals)) if vals else None
            for key in ['selected_Avg_L2_m', 'oracle_Avg_L2_m', 'selection_regret_m', 'oracle_hit_pct']:
                row[key + '_ci_low'], row[key + '_ci_high'] = cluster_ci([r[key] for r in rows], [r['scene_token'] for r in rows])
            grouped.append(row)
    writecsv('mode_metrics_by_scenario.csv', grouped)
    anchor_alignment()
    counter, decomposition, gain_rows = [], [], []
    for a, candidate_model in enumerate(METHODS):
        for b, selection_model in enumerate(METHODS):
            values = errors[a, np.arange(len(tokens)), selected[b]]
            for cat in CATEGORIES:
                mask = np.ones(len(tokens), bool) if cat == 'All' else scenario == cat
                row = {'scenario': cat, 'candidate_model': candidate_model, 'mode_index_from_model': selection_model,
                       'n_frames': int(mask.sum()), 'counterfactual_Avg_L2_m': float(values[mask].mean()),
                       'observed_output': a == b}
                row['scene_ci_low'], row['scene_ci_high'] = cluster_ci(values[mask], scenes[mask]); counter.append(row)
    for baseline in ['zeroshot', 'planning_only']:
        b = METHODS.index(baseline); o = METHODS.index('oel'); ix = np.arange(len(tokens))
        ebb = errors[b, ix, selected[b]]; ebo = errors[b, ix, selected[o]]
        eob = errors[o, ix, selected[b]]; eoo = errors[o, ix, selected[o]]
        total = ebb - eoo
        oracle_gain = errors[b].min(1) - errors[o].min(1)
        regret_reduction = total - oracle_gain
        selection_swap = .5 * ((ebb - ebo) + (eob - eoo))
        trajectory_swap = .5 * ((ebb - eob) + (ebo - eoo))
        assert np.allclose(total, selection_swap + trajectory_swap, atol=1e-9)
        for j, t in enumerate(tokens):
            gain_rows.append({'baseline': baseline, 'sample_token': t, 'scene_token': scenes[j], 'scenario': scenario[j],
                              'selected_L2_gain_m': float(total[j]), 'oracle_candidate_gain_m': float(oracle_gain[j]),
                              'selection_regret_reduction_m': float(regret_reduction[j]),
                              'fixed_candidates_selection_swap_gain_m': float(selection_swap[j]),
                              'fixed_mode_trajectory_swap_gain_m': float(trajectory_swap[j]),
                              'selection_mode_changed': bool(selected[b, j] != selected[o, j])})
        for cat in CATEGORIES:
            mask = np.ones(len(tokens), bool) if cat == 'All' else scenario == cat
            row = {'scenario': cat, 'baseline': baseline, 'comparison': 'baseline_minus_OEL', 'n_frames': int(mask.sum())}
            for key, value in [('selected_L2_gain_m', total), ('oracle_candidate_gain_m', oracle_gain),
                               ('selection_regret_reduction_m', regret_reduction),
                               ('fixed_candidates_selection_swap_gain_m', selection_swap),
                               ('fixed_mode_trajectory_swap_gain_m', trajectory_swap)]:
                row[key] = float(value[mask].mean())
                row[key + '_ci_low'], row[key + '_ci_high'] = cluster_ci(value[mask], scenes[mask])
            row['selection_mode_changed_pct'] = float((selected[b, mask] != selected[o, mask]).mean() * 100)
            row['OEL_lower_regret_pct'] = float((regret_reduction[mask] > TOL).mean() * 100)
            row['OEL_better_oracle_pct'] = float((oracle_gain[mask] > TOL).mean() * 100)
            row['OEL_lower_selected_error_pct'] = float((total[mask] > TOL).mean() * 100)
            row['regret_fraction_of_mean_gain_pct'] = 100 * row['selection_regret_reduction_m'] / row['selected_L2_gain_m'] if abs(row['selected_L2_gain_m']) > .001 else None
            decomposition.append(row)
    writecsv('mode_index_interventions_by_scenario.csv', counter)
    writecsv('planning_gain_decomposition_by_scenario.csv', decomposition)
    writecsv('per_frame_gain_decomposition.csv', gain_rows)
    protocol = {
        'n_common_complete_GT_frames': len(tokens), 'n_methods': 3, 'n_modes_per_GT_command': 6,
        'n_candidate_evaluations': len(mode_rows), 'categories': CATEGORIES,
        'planning_metric': 'Project Avg L2 = mean of cumulative first 2,4,6 timestep L2 errors; same GT-command used by native select().',
        'oracle_definition': 'Minimum Avg L2 among 6 candidates within the active GT command; retrospective human-GT diagnostic, not deployable selection, no collision-feasibility oracle.',
        'actual_selection_definition': 'Recover candidate matching real final_planning, then verify error equals the existing per-token planning table. Saved score argmax preferred only if it also matches final output.',
        'score_definition': 'Saved sigmoid scores after native collision rescore for the active GT command. Sigmoid outputs are not normalized mutually-exclusive mode probabilities. Pre-rescore logits were not saved.',
        'pairwise_score_order_accuracy_definition': 'For each frame, compare candidate pairs with GT errors differing by >1e-6m. Higher score should mean smaller error. A saved-score tie earns 0.5; average pairs within frame then frames. Constant-quality frames have N/A and are omitted only from this statistic.',
        'identity_decomposition': 'Selected gain = oracle candidate gain + selection regret reduction. An algebraic output decomposition, not causal attribution.',
        'index_intervention': 'Swap output selected-mode indices on verified identical fixed plan anchors. Candidate changes and index changes are diagnostic factors, not feature or attention interventions. Two-factor symmetric average of the two replacement orders is also reported.',
        'rescore_limitation': 'All use collision rescoring, but Zero-shot saved deployment uses corrected ego-box offset while Planning-only/OEL use legacy offset. Raw pre-rescore mode logits and complete 900-query pre-decoding outputs are unavailable. Zero-score modes are observed zeros consistent with -999 penalties; no claim that every zero is a verified individual collision veto.',
        'source_cache_audits': source_stats,
        'source_hashes': {str(p): digest(p) for p in [SCENARIO / 'scenario_labels.csv', SCENARIO / 'per_frame_planning.csv', ROOT / 'projects/mmdet3d_plugin/models/motion/decoder.py']},
        'original_results_signature': {m: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns} for m, p in PATHS.items()},
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print('MODE ANALYSIS COMPLETE', json.dumps(decomposition), flush=True)


if __name__ == '__main__':
    main()
