#!/usr/bin/env python
"""Five-module gradient figure in the existing draw_fig.py journal style.

Merge squared norms and shared inner products within each training pair BEFORE
taking norms/cosines. Average the resulting three pair-level values equally.
Only recorded original gradient statistics are used; no model run is needed.
"""
import csv
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter

OUT = Path(__file__).resolve().parent
GRAD = OUT.parent
STYLE = GRAD.parent/'scenario_experiments/mode_selection/draw_fig.py'
FIGURES = GRAD/'figures'
GROUPS = {
    'Visual encoder': ['visual_backbone', 'visual_neck'],
    'Detection head': ['detection_features_and_attention', 'detection_anchor_encoder',
                       'detection_box_regression', 'detection_classification', 'detection_quality'],
    'Shared agent feature': ['ego_image_encoder', 'shared_temporal_attention',
                             'shared_agent_attention', 'shared_norm_ffn_projection',
                             'shared_map_attention'],
    'Motion head': ['motion_anchor_encoder', 'motion_classification_output',
                    'motion_regression_output'],
    'Planning head': ['planning_anchor_encoder', 'planning_classification_output',
                      'planning_regression_output', 'planning_status_output'],
}
OMITTED_MODULES = {
    'Map head': ['map_features_and_attention', 'map_regression', 'map_classification'],
}
EXCLUDED = {'unused_depth_branch', 'fixed_motion_planning_anchors'}


def read(path):
    return list(csv.DictReader(open(path)))


def write(path, rows):
    with open(path, 'w') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate():
    raw = read(GRAD/'module_gradients.csv')
    parameters = read(GRAD/'parameter_gradients.csv')
    trials = sorted({int(r['trial']) for r in raw})
    assert trials == [0, 1, 2]
    all_groups = dict(GROUPS, **OMITTED_MODULES)
    assigned = [g for groups in all_groups.values() for g in groups]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) | EXCLUDED == {r['group'] for r in raw}
    training = json.loads((GRAD/'training_samples.json').read_text())
    assert sum(r['n_matched_agents'] for r in training) == 8
    pair_rows, summary = [], []
    for label, groups in all_groups.items():
        by_pair = []
        for trial in trials:
            rr = [r for r in raw if int(r['trial']) == trial and r['group'] in groups]
            pp = [r for r in parameters if int(r['trial']) == trial and r['group'] in groups]
            row = dict(module=label, trial=trial,
                       trainable_parameter_tensors=sum(int(r['trainable_parameter_tensors']) for r in rr),
                       frozen_parameter_tensors=sum(int(r['frozen_parameter_tensors']) for r in rr),
                       shared_parameter_tensors=sum(int(r['shared_tensors']) for r in rr))
            for loss in ['plan', 'evo']:
                norm2 = sum(float(r[loss+'_norm2']) for r in rr)
                reached = sum(int(r['trainable_parameter_tensors'])-int(r[loss+'_none_tensors']) for r in rr)
                row[loss+'_state'] = 'none' if not reached else 'zero' if norm2 == 0 else 'nonzero'
                row[loss+'_norm2'] = norm2
                row[loss+'_grad_norm'] = math.sqrt(norm2) if reached else None
                # Independent check against individual parameter norms.
                check = sum(float(p[loss+'_grad_norm'])**2 for p in pp
                            if p['trainable'] == 'True' and p[loss+'_grad_norm'])
                assert math.isclose(check, norm2, rel_tol=1e-11, abs_tol=1e-11)
            for field in ['shared_dot', 'shared_plan_norm2', 'shared_evo_norm2']:
                row[field] = sum(float(r[field]) for r in rr)
            # Inner products independently reconstructed from per-parameter cosines.
            dot = sum(float(p['gradient_cosine'])*float(p['plan_grad_norm'])*float(p['evo_grad_norm'])
                      for p in pp if p['gradient_cosine'])
            assert math.isclose(dot, row['shared_dot'], rel_tol=1e-10, abs_tol=1e-10)
            a, b = row['shared_plan_norm2'], row['shared_evo_norm2']
            row['shared_cosine'] = row['shared_dot']/math.sqrt(a*b) if a > 0 and b > 0 else None
            by_pair.append(row)
            pair_rows.append(row)
        item = dict(module=label, n_training_pairs=3,
                    trainable_parameter_tensors=by_pair[0]['trainable_parameter_tensors'],
                    frozen_parameter_tensors=by_pair[0]['frozen_parameter_tensors'],
                    shared_parameter_tensors=by_pair[0]['shared_parameter_tensors'])
        for loss in ['plan', 'evo']:
            vals = [r[loss+'_grad_norm'] for r in by_pair if r[loss+'_grad_norm'] is not None]
            item['mean_'+loss+'_grad_norm'] = float(np.mean(vals)) if vals else None
            item[loss+'_state'] = 'none' if not vals else 'zero' if max(vals) == 0 else 'nonzero'
            assert len(vals) in [0, 3]
        cos = [r['shared_cosine'] for r in by_pair if r['shared_cosine'] is not None]
        item['mean_per_pair_shared_cosine'] = float(np.mean(cos)) if cos else None
        item['min_per_pair_shared_cosine'] = min(cos) if cos else None
        item['max_per_pair_shared_cosine'] = max(cos) if cos else None
        summary.append(item)
    # Exclusions remove neither active gradients nor a shared inner product.
    for r in raw:
        if r['group'] in EXCLUDED:
            assert float(r['plan_norm2']) == float(r['evo_norm2']) == float(r['shared_dot']) == 0
    global_rows = read(GRAD/'global_gradient_alignment.csv')
    for trial in trials:
        rr = [r for r in pair_rows if r['trial'] == trial]
        p2, e2 = sum(r['plan_norm2'] for r in rr), sum(r['evo_norm2'] for r in rr)
        reference = next(r for r in raw if int(r['trial']) == trial)
        assert math.isclose(p2, sum(float(r['plan_norm2']) for r in raw if int(r['trial']) == trial), rel_tol=1e-12)
        assert math.isclose(e2, sum(float(r['evo_norm2']) for r in raw if int(r['trial']) == trial), rel_tol=1e-12)
    write(OUT/'all_modules_per_pair_gradients.csv', pair_rows)
    write(OUT/'all_modules_summary.csv', summary)
    write(OUT/'omitted_module_summary.csv', [r for r in summary if r['module'] in OMITTED_MODULES])
    write(OUT/'per_pair_gradients.csv', [r for r in pair_rows if r['module'] in GROUPS])
    summary = [r for r in summary if r['module'] in GROUPS]
    write(OUT/'module_summary.csv', summary)
    write(OUT/'module_mapping.csv', [dict(module=module, original_group=g)
                                     for module, groups in GROUPS.items() for g in groups])
    return summary


def draw_heatmaps(fig, summary, positions):
    """Draw both vector heatmaps into caller-supplied figure rectangles."""
    # run_path reads the author's current styling without executing main().
    style = runpy.run_path(str(STYLE))
    module_names = list(GROUPS)
    n_modules = len(module_names)
    palette = style['BAR_COLORS']
    blue = palette['Zero-shot']
    teal = palette['OEL-AD']
    sand = palette['Planning-only']
    blue_dark = style['LINE_COLORS']['Zero-shot']
    norm_cmap = LinearSegmentedColormap.from_list('draw_fig_norm', ['#FFFFFF', '#E5EDF3', blue, blue_dark])
    cosine_cmap = LinearSegmentedColormap.from_list('draw_fig_cosine', [sand, '#FFFFFF', teal])
    norm_cmap.set_bad('#F2F2F2')
    cosine_cmap.set_bad('#F2F2F2')
    values = np.asarray([[r['mean_plan_grad_norm'] if r['mean_plan_grad_norm'] is not None else np.nan,
                          r['mean_evo_grad_norm'] if r['mean_evo_grad_norm'] is not None else np.nan]
                         for r in summary])
    cosine = np.asarray([[r['mean_per_pair_shared_cosine'] if r['mean_per_pair_shared_cosine'] is not None else np.nan]
                         for r in summary])
    ax_norm = fig.add_axes(positions['norm'])
    cax_norm = fig.add_axes(positions['norm_colorbar'])
    ax_cos = fig.add_axes(positions['cosine'])
    cax_cos = fig.add_axes(positions['cosine_colorbar'])
    image_norm = ax_norm.imshow(np.ma.masked_invalid(values), aspect='auto',
                               cmap=norm_cmap, norm=LogNorm(vmin=.1, vmax=100), interpolation='nearest')
    image_cos = ax_cos.imshow(np.ma.masked_invalid(cosine), aspect='auto',
                             cmap=cosine_cmap, norm=Normalize(-1, 1), interpolation='nearest')
    for ax in [ax_norm, ax_cos]:
        ax.set_yticks(range(n_modules))
        ax.tick_params(axis='both', direction='out', length=3.4, width=.9,
                       colors='black', labelsize=9.4)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(1.05)
        ax.set_yticks(np.arange(.5, n_modules-.5, 1), minor=True)
        ax.grid(which='minor', axis='y', color='#C6C6C6', linestyle=':', linewidth=.65)
        ax.tick_params(which='minor', length=0)
    ax_norm.set_yticklabels(module_names, fontsize=10.8)
    ax_norm.tick_params(axis='y', pad=8)
    for label in ax_norm.get_yticklabels():
        label.set_fontweight('normal')
        label.set_color('black')
    ax_cos.set_yticklabels([])
    ax_cos.tick_params(axis='y', length=0)
    ax_norm.set_xticks([0, 1])
    ax_norm.set_xticklabels(['L_plan', 'L_evo'], fontsize=10.8)
    ax_cos.set_xticks([0])
    ax_cos.set_xticklabels(['Shared parameters'], fontsize=9.4)
    for i, row in enumerate(summary):
        for j, key in enumerate(['mean_plan_grad_norm', 'mean_evo_grad_norm']):
            value = row[key]
            label = 'None' if value is None else format(value, '.3g')
            ax_norm.text(j, i, label, ha='center', va='center', fontsize=11,
                         color='black', fontweight='normal')
        value = row['mean_per_pair_shared_cosine']
        ax_cos.text(0, i, 'N/A' if value is None else '%+.3f' % value,
                    ha='center', va='center', fontsize=11, color='black',
                    fontweight='normal')
    cb = fig.colorbar(image_norm, cax=cax_norm)
    cb.set_ticks([.1, 1, 10, 100])
    cb.set_ticklabels(['0.1', '1', '10', '100'])
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=9.4, width=.9, length=3.4)
    cc = fig.colorbar(image_cos, cax=cax_cos)
    cc.set_ticks([-1, -.5, 0, .5, 1])
    cc.set_ticklabels(['−1', '−0.5', '0', '0.5', '1'])
    cc.ax.tick_params(labelsize=9.4, width=.9, length=3.4)
    for bar in [cb, cc]:
        bar.outline.set_edgecolor('black')
        bar.outline.set_linewidth(.85)
    return style['SERIF'], {'norm': ax_norm, 'cosine': ax_cos,
                            'norm_colorbar': cax_norm, 'cosine_colorbar': cax_cos}


def plot(summary):
    fig = plt.figure(figsize=(8.5, 3.1), facecolor='white')
    # Reduce the gap while leaving space for the norm colorbar tick labels.
    positions = {'norm': [.268, .13, .325, .71],
                 'norm_colorbar': [.610, .13, .014, .71],
                 'cosine': [.690, .13, .13, .71],
                 'cosine_colorbar': [.838, .13, .014, .71]}
    font, axes = draw_heatmaps(fig, summary, positions)
    fig.suptitle('Mean raw gradient L2 norm and mean per-pair shared cosine',
                 x=.48, y=.98, fontsize=12.5, fontweight='bold', color='black')
    destination = FIGURES/'module_gradient_flow_compact'
    for suffix in ['pdf', 'png']:
        fig.savefig(str(destination)+'.'+suffix, dpi=450, facecolor='white',
                    bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    return font, str(destination)


def main():
    inputs = [GRAD/'module_gradients.csv', GRAD/'parameter_gradients.csv',
              GRAD/'training_samples.json', STYLE,
              FIGURES/'module_gradient_flow.png', FIGURES/'module_gradient_flow.pdf']
    original = {str(p): sha(p) for p in inputs}
    summary = aggregate()
    font, destination = plot(summary)
    assert original == {str(p): sha(p) for p in inputs}
    protocol = dict(status='passed', modules=GROUPS, n_modules=len(GROUPS),
                    omitted_active_modules=OMITTED_MODULES,
                    display_scope='Detection component displayed; Map component omitted from this view. Both remain in all_modules_summary.csv. All row labels and cell text are regular black, without row emphasis borders.',
                    n_training_pairs=3, n_native_evo_matches=8,
                    gradient_source='Original recorded training-pair gradients; no new model inference or backward',
                    norm='For each pair, sqrt(sum original module squared norms); then mean of 3 pair norms',
                    cosine='For each pair, sum shared inner products / sqrt(sum shared plan squared norms * sum shared Evo squared norms); then arithmetic mean over 3 pairs',
                    shared_agent_feature='Parameters producing the joint Agent/Ego instance_feature via shared temporal/agent/map attention, FFN/norm/projection and ego image encoder; NOT activation gradient magnitudes',
                    absent_gradient='None is not a materialized zero. Undefined cosine is N/A.',
                    excluded={g: 'No measured gradient under either loss; frozen anchors or unused auxiliary depth branch' for g in sorted(EXCLUDED)},
                    parameter_level_reconstruction_checks=True,
                    original_inputs_and_figures_SHA256_unchanged=True,
                    font=font, style_reference=str(STYLE), output_stem=destination,
                    input_SHA256=original)
    (OUT/'protocol_and_validation.json').write_text(json.dumps(protocol, indent=2))
    (OUT/'README.md').write_text(
        '# Compact module gradient flow\n\n'
        'Uses the original 3 training pairs (8 native Evo matches), not full-validation statistics. '
        'This is a parameter-gradient figure; the Shared agent feature row names the parameter block '
        'that produces shared Agent/Ego features. It is not an activation-gradient row.\n\n'
        'Within each pair, combine squared parameter norms and shared inner products before '
        'calculating the module norm or cosine. Average these pair-level quantities across 3 pairs. '
        'Fine-module cosine values are never directly averaged to obtain merged-module cosine.\n\n'
        'The frozen anchors and unused depth branch have no gradient for either objective and '
        'are excluded from the five displayed modules. Detection head is shown separately, not labelled as all Perception heads. '
        'Other absent paths retain None / N/A.\n\n'
        'Map head is omitted from this view; full module scope and sampling details are retained here and in protocol_and_validation.json. '
        'Its values remain in omitted_module_summary.csv and all_modules_summary.csv. '
        'The prior combined Perception heads figure is retained in previous_perception_heads/. '
        'Positive means do not establish positive alignment for every training pair or for the entire model.\n\n'
        'All module labels and cell annotations use regular black text, without a highlighted row border. '
        'Norm colors use LogNorm(0.1,100); cosine uses [-1,1]. '
        'Evo gradients are raw, before the update weight 0.5.\n\n'
        'The figure uses one combined title, with no separate (a)/(b) headings, '
        'sample-count banner or explanatory footer. Those protocol details remain in this README and JSON.\n\n'
        'Module membership, per-pair sufficient statistics and summary values are saved in the CSVs. '
        'The original input files, original module_gradient_flow figures and draw_fig.py remain unchanged.\n\n'
        'Reproduce with the project Python environment:\n\n'
        '`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/gradient_analysis/compact_module_gradient_flow/plot.py`\n\n'
        'Outputs: `../figures/module_gradient_flow_compact.pdf` and `.png`.\n')
    print(json.dumps({'font': font, 'output_stem': destination, 'n_modules': len(GROUPS),
                      'parameter_level_checks': 'passed', 'original_files_unchanged': True,
                      'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
