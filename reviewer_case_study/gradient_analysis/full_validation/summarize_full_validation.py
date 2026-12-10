#!/usr/bin/env python
"""Token-aligned full-validation summaries, paired scene CIs and real figures."""
import ast
import csv
import hashlib
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1]
ROOT = CASE.parent
CATS = ['All', 'Straight', 'Curved', 'Intersection']
ARMS = ['no_update', 'evo_trial0', 'evo_trial1', 'evo_trial2']


def read(path):
    return list(csv.DictReader(open(path)))


def write(path, rows):
    with open(path, 'w') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def margin(logits, k):
    return float(logits[k] - np.delete(logits, k).max())


def candidate_errors(xy, gt):
    err = np.linalg.norm(xy - gt[None], axis=-1)
    return np.stack([err[:, :k].mean(-1) for k in [2, 4, 6]], -1).astype(float).mean(-1)


def collect():
    manifest = read(HERE/'validation_manifest.csv')
    signature = hashlib.sha256(((HERE/'protocol.json').read_text()+
                (HERE/'training_replay.json').read_text()).encode()).hexdigest()
    with open(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl', 'rb') as f:
        infos = {i['token']: i for i in pickle.load(f)['infos']}
    saved, rows, pairs, scores, noises, geometries = {}, [], [], [], [], {}
    for path in sorted((HERE/'results/scene_outputs').glob('*.npz')):
        z = np.load(path)
        assert list(z['arms']) == ARMS
        assert str(z['signature']) == signature
        assert z['planning'].shape == (4, len(z['sample_tokens']), 6, 6, 2)
        for key in ['planning', 'raw_logits', 'post_logits']:
            assert np.isfinite(z[key]).all(), (path, key)
        for j, token in enumerate(z['sample_tokens']):
            token = str(token)
            assert token not in saved
            saved[token] = (str(path), j)
            index = int(z['indices'][j])
            m = manifest[index]
            info = infos[token]
            assert token == m['sample_token'] and str(z['scene_token']) == m['scene_token'] == info['scene_token']
            warm = [int(k) for k in m['warmup_indices'].split()]
            assert len(warm) == int(m['n_warmup_frames']) <= 2
            assert all(manifest[k]['scene_token'] == m['scene_token'] and k < index for k in warm)
            if m['valid_3s_GT'] != 'True':
                continue
            assert np.all(info['gt_ego_fut_masks'])
            gt = info['gt_ego_fut_trajs'].cumsum(0)
            errors = [candidate_errors(xy, gt) for xy in z['planning'][:, j]]
            fixed = int(errors[0].argmin())
            base_raw, base_post = z['raw_logits'][0, j], z['post_logits'][0, j]
            br, bp = int(base_raw.argmax()), int(base_post.argmax())
            base_margin = margin(base_raw, fixed)
            base_raw_regret = float(errors[0][br] - errors[0].min())
            base_post_regret = float(errors[0][bp] - errors[0].min())
            geometries[token] = dict(GT=gt, planning=z['planning'][:, j].copy(),
                                     raw_logits=z['raw_logits'][:, j].copy(),
                                     post_logits=z['post_logits'][:, j].copy(), fixed=fixed)
            for ai, arm in enumerate(ARMS):
                raw, post = z['raw_logits'][ai, j], z['post_logits'][ai, j]
                kr, kp = int(raw.argmax()), int(post.argmax())
                e = errors[ai]
                r = dict(sample_token=token, scene_token=m['scene_token'], dataset_index=index,
                         scenario=m['scenario'], arm=arm, trial=ai-1, n_warmup_frames=int(m['n_warmup_frames']),
                         in_original_comparison=int(m['in_original_comparison'] == 'True'),
                         fixed_GT_best_mode=fixed, own_GT_best_mode=int(e.argmin()),
                         raw_selected_mode=kr, post_selected_mode=kp,
                         raw_fixed_GT_best_margin=margin(raw, fixed),
                         post_fixed_GT_best_margin=margin(post, fixed),
                         raw_own_GT_best_margin=margin(raw, int(e.argmin())),
                         oracle_Avg_L2_m=float(e.min()), raw_selected_Avg_L2_m=float(e[kr]),
                         post_selected_Avg_L2_m=float(e[kp]),
                         raw_selection_regret_m=float(e[kr]-e.min()),
                         post_selection_regret_m=float(e[kp]-e.min()),
                         raw_oracle_hit_pct=float(e[kr] <= e.min()+1e-6)*100,
                         post_oracle_hit_pct=float(e[kp] <= e.min()+1e-6)*100,
                         raw_mode_changed_from_baseline=int(kr != br),
                         post_mode_changed_from_baseline=int(kp != bp),
                         rescore_changed_selected_mode=int(kr != kp),
                         n_rescore_penalized_modes=int(z['n_rescore_penalized_modes'][ai, j]),
                         max_detection_confidence=float(z['max_detection_confidence'][ai, j]),
                         raw_logits_Linf_change=float(np.abs(raw-base_raw).max()),
                         candidate_xy_Linf_change_m=float(np.abs(z['planning'][ai, j]-z['planning'][0, j]).max()),
                         delta_fixed_GT_best_margin=margin(raw, fixed)-base_margin,
                         delta_raw_regret_m=float(e[kr]-e.min())-base_raw_regret,
                         delta_post_regret_m=float(e[kp]-e.min())-base_post_regret)
                rows.append(r)
                if ai:
                    pairs.append(r)
                for mode in range(6):
                    scores.append(dict(sample_token=token, scene_token=m['scene_token'], scenario=m['scenario'],
                                       arm=arm, mode=mode, raw_logit=float(raw[mode]), post_logit=float(post[mode]),
                                       candidate_Avg_L2_m=float(e[mode]), is_fixed_GT_best=int(mode == fixed),
                                       is_raw_selected=int(mode == kr), is_post_selected=int(mode == kp)))
            if j == int(z['noise_position']):
                for repeat in range(2):
                    raw = z['noise_raw_logits'][repeat]
                    e = candidate_errors(z['noise_planning'][repeat], gt)
                    k = int(raw.argmax())
                    noises.append(dict(sample_token=token, scene_token=m['scene_token'], scenario=m['scenario'],
                                       repeat=repeat+1, raw_logit_Linf_difference=float(np.abs(raw-base_raw).max()),
                                       fixed_margin_difference=margin(raw, fixed)-base_margin,
                                       candidate_xy_Linf_difference_m=float(np.abs(z['noise_planning'][repeat]-z['planning'][0, j]).max()),
                                       raw_regret_difference_m=float(e[k]-e.min())-base_raw_regret,
                                       raw_mode_changed=int(k != br)))
        z.close()
    assert set(saved) == {m['sample_token'] for m in manifest}, 'Full input-set coverage required'
    assert len(rows) == 4*3163 and len(pairs) == 3*3163
    assert len({r['sample_token'] for r in rows}) == 3163
    write(HERE/'per_frame_metrics.csv', rows)
    write(HERE/'paired_changes.csv', pairs)
    write(HERE/'six_mode_scores.csv', scores)
    write(HERE/'cached_first_frame_replay.csv', noises)
    noise_dir = HERE/'noise_replay/scene_outputs'
    t0 = time.time()
    while len(list(noise_dir.glob('*.json'))) < 94:
        assert time.time()-t0 < 180, 'Run replay_validation_noise.py --worker 0 / 1 before summarizing'
        print('Waiting for warmed-up native no-update replays:', len(list(noise_dir.glob('*.json'))), '/94', flush=True)
        time.sleep(5)
    noises = [r for p in sorted(noise_dir.glob('*.json')) for r in json.loads(p.read_text())]
    assert len(noises) == 188 and len({r['scene_token'] for r in noises}) == 94
    assert all(r['n_warmup_frames'] == 2 for r in noises)
    write(HERE/'no_update_replay.csv', noises)
    return rows, pairs, noises, geometries, len(saved)


def summarize(rows, pairs, file_prefix=''):
    by_token = {}
    for r in rows:
        by_token.setdefault(r['sample_token'], {})[r['arm']] = r
    frame_rows = []
    for token, rr in by_token.items():
        b = rr['no_update']
        evo = [rr[a] for a in ARMS[1:]]
        f = dict(sample_token=token, scene_token=b['scene_token'], scenario=b['scenario'])
        for prefix, key in [('margin', 'raw_fixed_GT_best_margin'),
                            ('raw_regret', 'raw_selection_regret_m'),
                            ('post_regret', 'post_selection_regret_m')]:
            f['baseline_'+prefix] = b[key]
            f['evo_'+prefix] = float(np.mean([r[key] for r in evo]))
            f['delta_'+prefix] = f['evo_'+prefix]-f['baseline_'+prefix]
        frame_rows.append(f)
    write(HERE/(file_prefix+'per_frame_direction_averages.csv'), frame_rows)
    fields = [k for k in frame_rows[0] if k not in ['sample_token', 'scene_token', 'scenario']]
    summary, trial_summary = [], []
    for cat in CATS:
        rr = [r for r in frame_rows if cat == 'All' or r['scenario'] == cat]
        scenes = sorted({r['scene_token'] for r in rr})
        scene_map = {s: j for j, s in enumerate(scenes)}
        ids = np.asarray([scene_map[r['scene_token']] for r in rr])
        n = np.bincount(ids, minlength=len(scenes))
        rng = np.random.RandomState(0)
        draws = rng.randint(len(scenes), size=(10000, len(scenes)))
        weights = np.stack([np.bincount(draw, minlength=len(scenes)) for draw in draws])
        out = dict(scenario=cat, n_frames=len(rr), n_scenes=len(scenes),
                   training_directions=3, paired_observations=len(rr)*3, bootstrap_replicates=10000)
        for key in fields:
            values = np.asarray([r[key] for r in rr])
            sums = np.bincount(ids, weights=values, minlength=len(scenes))
            bootstrap = (weights@sums)/(weights@n)
            lo, hi = np.percentile(bootstrap, [2.5, 97.5])
            out[key] = float(values.mean())
            out[key+'_ci_low'], out[key+'_ci_high'] = float(lo), float(hi)
        observations = [r for r in pairs if cat == 'All' or r['scenario'] == cat]
        for key in ['raw_mode_changed_from_baseline', 'post_mode_changed_from_baseline']:
            out[key+'_count'] = sum(r[key] for r in observations)
        out['positive_margin_changes'] = sum(r['delta_fixed_GT_best_margin'] > 0 for r in observations)
        out['negative_margin_changes'] = sum(r['delta_fixed_GT_best_margin'] < 0 for r in observations)
        summary.append(out)
        for trial in range(3):
            tt = [r for r in observations if r['trial'] == trial]
            z = dict(scenario=cat, trial=trial, n_frames=len(tt), n_scenes=len(scenes))
            for key in ['raw_fixed_GT_best_margin', 'delta_fixed_GT_best_margin',
                        'raw_selection_regret_m', 'post_selection_regret_m',
                        'delta_raw_regret_m', 'delta_post_regret_m']:
                z[key] = float(np.mean([r[key] for r in tt]))
            z['raw_mode_flips'] = sum(r['raw_mode_changed_from_baseline'] for r in tt)
            z['post_mode_flips'] = sum(r['post_mode_changed_from_baseline'] for r in tt)
            trial_summary.append(z)
    write(HERE/(file_prefix+'score_margin_by_scenario.csv'), summary)
    write(HERE/(file_prefix+'per_training_direction_summary.csv'), trial_summary)
    return summary, frame_rows


def plot(summary, frames, pairs, noise):
    dest = HERE/'figures'
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'serif', 'font.serif':['DejaVu Serif'],
                         'pdf.fonttype':42, 'ps.fonttype':42, 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False})
    def save(fig, stem):
        for suffix in ['png', 'pdf']:
            fig.savefig(str(dest/stem)+'.'+suffix, dpi=350, bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(4)
    for off, prefix, label, color in [(-.17, 'baseline', 'Evo-off (source initialization)', '#91acc3'),
                                     (.17, 'evo', 'Evo-on (one step; mean of 3 directions)', '#177f89')]:
        v = np.asarray([r[prefix+'_margin'] for r in summary])
        lo = np.asarray([r[prefix+'_margin_ci_low'] for r in summary])
        hi = np.asarray([r[prefix+'_margin_ci_high'] for r in summary])
        ax.bar(x+off, v, .30, color=color, label=label)
        ax.errorbar(x+off, v, yerr=[v-lo, hi-v], fmt='none', color='black', capsize=3, lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r['scenario']+'\nN='+str(r['n_frames']) for r in summary])
    ax.set_ylabel('Fixed GT-best raw-logit margin')
    ax.axhline(0, color='black', lw=.7)
    ax.grid(axis='y', alpha=.15)
    ax.legend(fontsize=8, loc='lower left')
    ax.set_title('Full validation: Evo-off / Evo-on | 95% scene-bootstrap CI')
    fig.tight_layout()
    save(fig, 'full_validation_score_margin')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, label in zip(axes, ['delta_margin', 'delta_raw_regret', 'delta_post_regret'],
                              ['Paired raw-margin change\n(positive is favorable)',
                               'Raw selection regret change (m)\n(negative is favorable)',
                               'Post-rescore regret change (m)\n(negative is favorable)']):
        v = np.asarray([r[key] for r in summary])
        lo = np.asarray([r[key+'_ci_low'] for r in summary])
        hi = np.asarray([r[key+'_ci_high'] for r in summary])
        ax.errorbar(x, v, yerr=[v-lo, hi-v], color='#177f89', marker='o', capsize=4, lw=1.2)
        ax.axhline(0, color='black', lw=.8)
        ax.set_xticks(x)
        ax.set_xticklabels(CATS, rotation=15)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('3 fixed Evo update directions; %s unique validation frames / %d scenes' %
                 (format(summary[0]['n_frames'], ','), summary[0]['n_scenes']))
    fig.tight_layout()
    save(fig, 'full_validation_paired_changes')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for ai, (ax, key) in enumerate(zip(axes, ['raw_mode_changed_from_baseline', 'post_mode_changed_from_baseline'])):
        counts = np.asarray([r[key+'_count'] for r in summary])
        denom = np.asarray([r['paired_observations'] for r in summary])
        ax.bar(x, counts/denom*100, color='#177f89')
        for j, (n, d) in enumerate(zip(counts, denom)):
            ax.text(j, n/d*100, '%d/%d' % (n, d), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(CATS, rotation=15)
        ax.set_ylabel('Selected-mode change (%)')
        ax.set_title('Raw scores' if ai == 0 else 'After collision re-scoring')
        ax.grid(axis='y', alpha=.15)
    fig.tight_layout()
    save(fig, 'full_validation_mode_changes')


def replace_draw_values(summary):
    path = CASE/'scenario_experiments/mode_selection/draw_fig.py'
    before = path.read_text()
    values = {'SCORE_MARGIN': {}, 'SCORE_MARGIN_CI': {}}
    for label, prefix in [('Evo-off', 'baseline'), ('Evo-on', 'evo')]:
        values['SCORE_MARGIN'][label] = [r[prefix+'_margin'] for r in summary]
        values['SCORE_MARGIN_CI'][label] = [max(r[prefix+'_margin']-r[prefix+'_margin_ci_low'],
                                            r[prefix+'_margin_ci_high']-r[prefix+'_margin']) for r in summary]
    lines = before.splitlines(True)
    starts = np.cumsum([0]+[len(line) for line in lines]).tolist()
    edits = []
    for node in ast.parse(before).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in values:
            name = node.targets[0].id
            for key, arr in zip(node.value.keys, node.value.values):
                for elt, value in zip(arr.elts, values[name][ast.literal_eval(key)]):
                    edits.append((starts[elt.lineno-1]+elt.col_offset,
                                  starts[elt.end_lineno-1]+elt.end_col_offset, repr(value)))
    assert len(edits) == 16
    after = before
    for start, end, replacement in sorted(edits, reverse=True):
        after = after[:start]+replacement+after[end:]
    # Exact text outside the 16 signed-number spans is preserved.
    def strip_target_values(source):
        ls = source.splitlines(True)
        offsets = np.cumsum([0]+[len(line) for line in ls]).tolist()
        spans = []
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in values:
                for arr in node.value.values:
                    spans.extend((offsets[e.lineno-1]+e.col_offset,
                                  offsets[e.end_lineno-1]+e.end_col_offset) for e in arr.elts)
        for a, b in sorted(spans, reverse=True):
            source = source[:a]+'<NUMBER>'+source[b:]
        return source
    assert strip_target_values(before) == strip_target_values(after)
    assert strip_target_values((HERE/'draw_fig_before.py').read_text()) == strip_target_values(after)
    backup = HERE/'draw_outputs_before'
    backup.mkdir(exist_ok=True)
    for suffix in ['png', 'pdf']:
        old = path.parent/('fig_scenario_planning_scoring.'+suffix)
        if old.exists() and not (backup/old.name).exists():
            shutil.copy2(str(old), str(backup/old.name))
    path.write_text(after)
    ns = {'__name__':'full_validation_plot', '__file__':str(path)}
    exec(compile(after, str(path), 'exec'), ns)
    ns['main']()
    (HERE/'draw_fig_values.json').write_text(json.dumps(values, indent=2))
    return dict(changed_numeric_values=16, all_other_source_text_unchanged=True,
                matches_original_snapshot_except_margin_numbers=True,
                file=str(path), values=values)


def report(summary, matched_summary, rows, pairs, noise, n_saved, update, geometries):
    import torch
    old_outputs = torch.load(str(HERE.parent/'validation_outputs.pt'), map_location='cpu')
    old_baseline = [r for r in old_outputs if r['trial'] == 0 and r['arm'] == 'no_update']
    crosscheck = []
    for old in old_baseline:
        token = old['sample_token']
        new = geometries[token]
        crosscheck.append(dict(sample_token=token, scene_token=old['scene_token'],
            scenario=old['scenario'], covered_by_full_validation=True,
            baseline_raw_logit_max_abs_difference=float(np.abs(new['raw_logits'][0]-old['raw_logits']).max()),
            baseline_trajectory_coordinate_max_abs_difference_m=float(np.abs(new['planning'][0]-old['planning']).max()),
            planning_GT_max_abs_difference_m=float(np.abs(new['GT']-old['GT']).max())))
    assert len(crosscheck) == 9 and all(r['planning_GT_max_abs_difference_m'] == 0 for r in crosscheck)
    write(HERE/'legacy_nine_frame_crosscheck.csv', crosscheck)
    protected = json.loads((HERE/'input_manifest.json').read_text())
    for path, old in protected.items():
        p = Path(path)
        assert p.stat().st_size == old['size'] and digest(p) == old['sha256'], path
    allrow = summary[0]
    if allrow['delta_margin_ci_low'] > 0:
        margin_statement = '全量配对ΔMargin的scene-bootstrap区间位于0上方，在这三个固定单步更新方向下观察到平均raw Margin提高。'
    elif allrow['delta_margin_ci_high'] < 0:
        margin_statement = '全量配对ΔMargin的scene-bootstrap区间位于0下方，在这三个固定单步更新方向下观察到平均raw Margin降低。'
    else:
        margin_statement = '全量配对ΔMargin的scene-bootstrap区间包含0，当前结果未显示稳健的平均raw Margin改善。'
    observations = len(pairs)
    nnoise_scenes = len({r['scene_token'] for r in noise})
    noise_margin = max(abs(r['fixed_margin_difference']) for r in noise)
    noise_logit = max(r['raw_logit_Linf_difference'] for r in noise)
    noise_flips = sum(r['raw_mode_changed'] for r in noise)
    noise_post_flips = sum(r['post_mode_changed'] for r in noise)
    checkfiles = list((HERE/'results').glob('worker*/cache_pipeline_checks.json'))
    checks = [r for p in checkfiles for r in json.loads(p.read_text())]
    validation = dict(status='passed', all_input_tokens_unique_and_covered=n_saved,
                      evaluable_tokens=3163, original_comparison_tokens=3159,
                      arm_frame_observations=len(rows),
                      paired_Evo_observations=observations, training_directions=3,
                      no_update_replay_scenes=nnoise_scenes, no_update_extra_replays=len(noise),
                      max_observed_replay_abs_margin_difference=noise_margin,
                      max_observed_replay_logit_difference=noise_logit,
                      raw_no_update_replay_mode_flips=noise_flips,
                      post_no_update_replay_mode_flips=noise_post_flips,
                      all_protected_original_inputs_SHA256_unchanged=True,
                      pipeline_exact_checks=len(checks),
                      pipeline_checked_unique_scenes=len({r['scene_token'] for r in checks}),
                      original_nine_frames_covered=len(crosscheck),
                      draw_fig_update=update)
    (HERE/'validation_results.json').write_text(json.dumps(validation, indent=2))
    lines = ['# 全验证集 Evo 单步更新：原始 Planning Scores 诊断', '',
             '**本次已实际完成全量模型前向，并非把原9帧结果扩充或复制。**', '',
             '- 原验证集全部3,727帧均保存六条候选、原始logits和碰撞重评分后的logits；其中实际有3,163帧具有完整3秒Planning GT。其余564帧不补造GT，也不计入这些统计。',
             '- 原(a)—(c)表基于三个旧输出的可靠共同匹配，含3,159个完整GT帧；另有4个GT完整帧未进入原共同匹配表。新推理直接记录sample token，四帧均纳入全量主统计，并使用原road_geometry.py同一地图规则补齐分类。原3,159帧的结果也独立保存，以便组合图各面板使用相同队列。',
             '- Evo-off使用共同源域初始化；Evo-on是原3个有效训练对各自从同一初始化独立执行一次Evo-only SGD更新。训练匹配数1/2/5。不是最终OEL-AD模型和Planning-only模型的比较，也不是完整适应训练。',
             '- 全验证集共9,489个更新前后配对，但只有3,163个不同验证帧。主表先平均每帧3个训练方向，再计算帧加权均值及95% scene-cluster bootstrap CI（10,000次，seed=0）；各方向单独统计也已保存。',
             '- 每帧重置原生时序状态，重放同scene前最多2帧预热；开头不足2帧时使用实际可用帧。Batch=1、FP32、TF32关闭。原生collision rescore启用，旧correct_ego_box_offset=False在所有条件保持一致。',
             '- 本次沿用原9帧机制诊断的时序重置协议；原(a)—(c)推理输出使用的长期时序历史可能不同，因此本次源模型L2/Regret用于单步配对诊断，不直接替换原论文主表。',
             '- Margin固定为未更新候选中GT Avg L2最小模式的raw logit减其余模式最大raw logit；该模式编号在更新后保持固定。正ΔMargin较好。Regret=所选候选Avg L2−该条件候选最小Avg L2；负ΔRegret较好。', '',
             '|道路|有效帧/scene|Evo-off Margin|Evo-on Margin|配对ΔMargin [95% CI]|ΔRaw Regret (m)|Raw/Post模式切换数（分母=3×帧数）|',
             '|---|---|---|---|---|---|---|']
    for r in summary:
        lines.append('|%s|%d/%d|%.8f|%.8f|%+.8g [%+.8g, %+.8g]|%+.8g|%d/%d（%d）|' % (
            r['scenario'], r['n_frames'], r['n_scenes'], r['baseline_margin'], r['evo_margin'],
            r['delta_margin'], r['delta_margin_ci_low'], r['delta_margin_ci_high'], r['delta_raw_regret'],
            r['raw_mode_changed_from_baseline_count'], r['post_mode_changed_from_baseline_count'], r['paired_observations']))
    lines += ['', margin_statement, '', '## 数值重放及解释范围', '',
              '在%d个scene中各用由scene token和固定seed确定的RNG抽取1个具有两帧预热的有效帧，额外做两次无更新完整前向。观测最大raw-logit差为%.8g，固定Margin最大绝对差为%.8g；raw/post模式切换分别%d/%d次。这些是有限重复的观测差异，不是严格误差界或显著性阈值。原生CUDA算子仍可能存在微小数值差异。另保留每scene首个有效帧（通常无预热）的缓存/完整前向检查，避免将其误当主要两帧预热的数值波动参考。' % (nnoise_scenes, noise_logit, noise_margin, noise_flips, noise_post_flips), '',
              '全量Evo更新观察中，Margin提高%d次、降低%d次。判断整体改善应查看配对ΔMargin及其scene CI，同时结合重放波动、各训练方向差异和选模是否改变，不能仅依据Evo-on/off两个绝对均值的大小。' % (
                  allrow['positive_margin_changes'], allrow['negative_margin_changes']), '',
              '全量验证覆盖只扩大了评估范围，训练干预仍只有3个单步方向；不能据此将最终OEL-AD的长期规划收益全部归因于原始评分头改善。', '',
              '## 文件', '',
              '- `score_margin_by_scenario.csv`：全量四类主统计及配对CI。',
              '- `matched_score_margin_by_scenario.csv`：原3,159帧共同匹配队列的同口径统计，对应组合图(d)。',
              '- `per_training_direction_summary.csv`：三个更新方向分别统计。',
              '- `per_frame_metrics.csv`、`paired_changes.csv`：逐sample token指标及配对变化。',
              '- `six_mode_scores.csv`：每个有效帧四条件的六模式原始/重评分logits及候选误差。',
              '- `results/scene_outputs/*.npz`：全部3,727帧四条件的真实轨迹和评分。',
              '- `no_update_replay.csv`：94个scene各一个固定随机两帧预热样本的188次无更新重复及数值波动；`cached_first_frame_replay.csv`为补充首帧缓存检查。',
              '- `training_replay.json`、`training_gradients/*.pt`：真实训练匹配检查和共享给两个worker的相同梯度（未保存新模型权重）。',
              '- `protocol.json`、`validation_manifest.csv`、`input_manifest.json`、`validation_results.json`：协议、样本覆盖、输入SHA和核验。',
              '- `legacy_nine_frame_crosscheck.csv`：原9帧均被新全量覆盖，GT完全一致；记录源模型重放的数值差异。',
              '- `figures/full_validation_score_margin.*`、`full_validation_paired_changes.*`、`full_validation_mode_changes.*`：全量图。',
              '- 原`mode_selection/draw_fig.py`仅更新(d)对应16个数值，其他代码保持完全一致；为兼容原对称yerr结构，以真实95%区间两侧较大距离作为半宽。该图的源码注释按原要求未改。', '',
              '复现：`bash reviewer_case_study/gradient_analysis/full_validation/run.sh`。两个推理worker按完整scene分片；同一初始checkpoint、同一保存梯度和参数更新用于所有scene。', '']
    (HERE/'summary.md').write_text('\n'.join(lines))
    print(json.dumps(validation, indent=2))
    print('FULL VALIDATION SUMMARY', json.dumps(summary, indent=2))


if __name__ == '__main__':
    rows, pairs, noise, geometries, n_saved = collect()
    summary, frames = summarize(rows, pairs)
    matched_summary, _ = summarize([r for r in rows if r['in_original_comparison']],
                                   [r for r in pairs if r['in_original_comparison']], 'matched_')
    plot(summary, frames, pairs, noise)
    update = replace_draw_values(matched_summary)
    report(summary, matched_summary, rows, pairs, noise, n_saved, update, geometries)
