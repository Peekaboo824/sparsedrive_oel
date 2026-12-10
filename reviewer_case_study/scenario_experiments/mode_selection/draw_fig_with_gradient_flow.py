#!/usr/bin/env python
"""Vector four-panel figure: existing planning panels plus compact gradients.

The original three-panel script and its figures remain unchanged. Panels (a-c)
use their original plotting functions, values, confidence intervals and physical
axes sizes. Panel (d) reuses the compact gradient renderer and recorded stats.
"""
import csv
import hashlib
import json
import runpy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.text import Text

OUT = Path(__file__).resolve().parent
CASE = OUT.parents[1]
GRAD = CASE/'gradient_analysis'
DRAW = OUT/'draw_fig.py'
COMPACT = GRAD/'compact_module_gradient_flow/plot.py'
TITLE_SIZE = 12.5
BODY_SIZE = 11


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original_paths = [DRAW, OUT/'fig_scenario_planning_scoring.png',
                      OUT/'fig_scenario_planning_scoring.pdf',
                      GRAD/'module_gradients.csv', GRAD/'parameter_gradients.csv',
                      GRAD/'compact_module_gradient_flow/module_summary.csv']
    before = {str(p): sha(p) for p in original_paths}
    style = runpy.run_path(str(DRAW))
    compact = runpy.run_path(str(COMPACT))
    # Recompute exact merged values using the audited sufficient statistics.
    summary = compact['aggregate']()
    expected_modules = list(compact['GROUPS'])
    actual_modules = [r['module'] for r in summary]
    if actual_modules != expected_modules:
        raise ValueError('Gradient summary does not match the configured modules: '
                         'expected %r, got %r' % (expected_modules, actual_modules))
    width, height = 18.2, 4.15
    fig = plt.figure(figsize=(width, height), facecolor='white')
    # Preserve the physical geometry of the existing 12.75-inch three-panel plot.
    original_width = 12.75
    left, right, wspace = .064, .995, .34
    axes_width = (right-left)*original_width/(3+2*wspace)
    axes_gap = wspace*axes_width
    axes = [fig.add_axes([(left*original_width+j*(axes_width+axes_gap))/width,
                          .17, axes_width/width, .62]) for j in range(3)]
    style['frame_axis'](axes[0], '(a) Planning L2', 'Avg. planning L2 (m)', (0, 1.17))
    style['grouped_bars'](axes[0], style['L2'], style['L2_CI'])
    style['frame_axis'](axes[1], '(b) Collision rate', 'Avg. collision rate (%)', (0, 6.0))
    style['grouped_bars'](axes[1], style['COLLISION'], style['COLLISION_CI'])
    style['frame_axis'](axes[2], '(c) Selection regret', 'Selection regret (m)', (0, .9))
    style['plot_regret'](axes[2])
    handles = [Patch(facecolor=style['BAR_COLORS'][m], edgecolor='black',
                     linewidth=.9, label=m) for m in style['METHODS']]
    legend = fig.legend(handles=handles, loc='upper center', ncol=4,
               bbox_to_anchor=(.5, .965), bbox_transform=fig.transFigure,
               frameon=False, fontsize=BODY_SIZE,
               columnspacing=1.8, handletextpad=.6, handlelength=1.45)
    # Compact d-panel layout in inches: 0.58-inch gap between the two heatmaps,
    # including the norm colorbar, instead of the original 1.46-inch gap.
    def rectangle(x, w):
        return [x/width, .17, w/width, .62]
    positions = {'norm': rectangle(14.80, 1.40),
                 'norm_colorbar': rectangle(16.27, .07),
                 'cosine': rectangle(16.78, .72),
                 'cosine_colorbar': rectangle(17.60, .07)}
    font, gradient_axes = compact['draw_heatmaps'](fig, summary, positions)
    gradient_title = fig.text(13.10/width, .79+10/(72*height),
             '(d) Gradient norms and shared cosine', ha='left', va='baseline',
             fontsize=TITLE_SIZE, fontweight='bold', color='black')
    # Apply one font policy after both imported renderers have created artists.
    # This covers heatmap cells, module labels, colorbars and legend as well as
    # planning-axis labels/ticks; the original renderers mix 9.4, 10.8 and 11 pt.
    titles = [ax._left_title for ax in axes] + [gradient_title]
    for ax in fig.axes:
        ax.tick_params(axis='both', which='both', labelsize=BODY_SIZE)
    # Leave more space between the longer scenario labels at the unified size.
    for ax in axes:
        ax.set_xlim(-.45, len(style['SCENARIOS'])-.55)
    fig.canvas.draw()
    for text in fig.findobj(Text):
        text.set_fontfamily(font)
        text.set_fontsize(BODY_SIZE)
        text.set_fontweight('normal')
        text.set_color('black')
    for title in titles:
        title.set_fontsize(TITLE_SIZE)
        title.set_fontweight('bold')
    fig.canvas.draw()
    visible_text = [text for text in fig.findobj(Text)
                    if text.get_visible() and text.get_text().strip()]
    for text in visible_text:
        expected = TITLE_SIZE if text in titles else BODY_SIZE
        assert text.get_fontsize() == expected
        assert text.get_fontweight() == ('bold' if text in titles else 'normal')
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    legend_center = (legend_box.x0+legend_box.x1)/2
    figure_center = (fig.bbox.x0+fig.bbox.x1)/2
    assert abs(legend_center-figure_center) < 1e-6
    destination = OUT/'fig_scenario_planning_gradient_flow'
    for suffix in ['png', 'pdf']:
        fig.savefig(str(destination)+'.'+suffix, dpi=450, facecolor='white',
                    bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    assert before == {str(p): sha(p) for p in original_paths}
    protocol = dict(status='passed', output_stem=str(destination),
        layout='One row: planning L2, collision rate, selection regret, gradient norms + shared cosine',
        original_three_panel_figures_and_script_unchanged=True,
        all_input_statistic_hashes_unchanged=True,
        planning_panels='Original data dictionaries and plotting functions from draw_fig.py; original physical axes widths/heights retained, typography unified across all panels',
        gradient_panel='Original compact gradient renderer; actual Detection head values, no Map aggregation, no shared-feature label emphasis or row outlines',
        gradient_modules=actual_modules,
        norm_color_scale='logarithmic, vmin=0.1 vmax=100', cosine_color_scale=[-1, 1],
        samples={'target_planning_frames':3159, 'target_validation_scenes':94,
                 'source_reference_frames':13066, 'source_role':'Singapore training-scene reference, not held out',
                 'gradient_training_pairs':3, 'gradient_native_evo_matches':8},
        caption_protocol='Panels (a-c) are final-model evaluation; panel (d) is a separate three-training-pair parameter-gradient diagnostic. None is no gradient; N/A is undefined cosine. Map is not displayed; full module statistics remain available.',
        font=font, title_fontsize_pt=TITLE_SIZE, title_fontweight='bold',
        body_and_legend_fontsize_pt=BODY_SIZE,
        visible_text_fontsize_and_weight_checks_passed=True,
        legend_anchor=[.5, .965], legend_centered_on_entire_figure=True,
        legend_center_error_pixels=abs(legend_center-figure_center),
        heatmap_gap_inches=.58, input_SHA256=before,
        script_SHA256=sha(Path(__file__)), gradient_renderer_SHA256=sha(COMPACT))
    (OUT/'fig_scenario_planning_gradient_flow_protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps(protocol, indent=2))


if __name__ == '__main__':
    main()
