#!/usr/bin/env python
"""Draw the measured Stage2-v2 matching figure from embedded real statistics.

Run directly: python draw_matching_quality_robustness_standalone_12x6.py
Requires only NumPy and Matplotlib; no CSV, checkpoint, inference, pandas, or
other plotting script is loaded. Project Times New Roman files are registered
when available; installed Times New Roman also works. --font-dir can supply them.

Visual parameters follow draw_entropy_performance_conditional_shift10_demo_12x6.py.
Only its visual style is reused, not its demonstration data or coordinate shifts.
Counts and precomputed scene-bootstrap intervals below are real v2 diagnostics.
Precision uses the project's ordinary GT association protocol, including
ambiguous assignments accepted by that protocol. Missing GT associations
remain unverifiable; unmatched queries remain in the coverage denominator.
Unknown separation remains in DATA and overall precision, but is not plotted
on the distance axis. Its statistics are recorded in the source JSON.
>=8m precision has no error bar: an all-success percentile bootstrap is degenerate.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'reviewer_case_study/matching_analysis/figures'
STEM = 'matching_quality_robustness'
MODEL_TITLE = 'Stage2 v2 — geometry-aware matching'
TITLE_SIZE = 28
BODY_SIZE = 24
TICK_SIZE = 20
FRAME_WIDTH = 2.5
TICK_WIDTH = 2.0
LINE_WIDTH = 2.8
CANVAS_SIZE = (12, 6)
GRID_WIDTH = .8
ERROR_WIDTH = TICK_WIDTH
COLORS = ('#7D94A6', '#5E9D92')
METHODS = ('Nearest Neighbor', 'Hungarian')
DISTANCE_LABELS = ('0–2', '2–4', '4–8', '≥8')
SEPARATION_GROUPS = DISTANCE_LABELS + ('Unknown',)
SELECTED_COUNT = 36330
ROBUSTNESS_YLIMITS = (89, 102)
PRECISION_PROTOCOL = 'ordinary_project_gt_association'

# Measured source: matching_analysis/runs/stage2_v2_20261107_003554/.
# Ratios are calculated from counts; confidence intervals are the previously
# measured 10,000 scene-cluster bootstrap percentiles, seed 20261106.
# Editing guide: bar heights come from correct/evaluable and matched/SELECTED_COUNT.
# *_ci fields specify absolute percentage endpoints of error bars, not bar heights.
# Independence from external files does not remove these internal relationships.
DATA = {
    'Nearest Neighbor': {
        'correct': 10859, 'evaluable': 11537, 'matched': 20129,
        'unverifiable': 8592,
        'precision_ci': (92.78823718264037, 95.30292733291559),
        'coverage_ci': (51.878437843784376, 58.98814528694038),
        'distance_correct': (435, 3901, 3884, 1561, 1078),
        'distance_evaluable': (468, 3988, 3886, 1561, 1634),
        'distance_ci_low': (90.11755759337956, 96.83611313299366,
                            99.87039749004602, None, 61.75805969263084),
        'distance_ci_high': (95.35458871812784, 98.6217466536663,
                             100.0, None, 69.90858003277958),
    },
    'Hungarian': {
        'correct': 10711, 'evaluable': 11178, 'matched': 18353,
        'unverifiable': 7175,
        'precision_ci': (94.73506928774542, 96.77729205279114),
        'coverage_ci': (46.87959142222409, 54.273176626726055),
        'distance_correct': (428, 3856, 3845, 1541, 1041),
        'distance_evaluable': (454, 3902, 3846, 1541, 1435),
        'distance_ci_low': (91.42857142857143, 98.17951795146635,
                            99.9155862869321, None, 68.42927482533835),
        'distance_ci_high': (96.58395282111475, 99.34128108559982,
                             100.0, None, 76.43569867190801),
    },
}

STYLE_RC = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': BODY_SIZE,
    'axes.titlesize': TITLE_SIZE,
    'axes.labelsize': BODY_SIZE,
    'xtick.labelsize': TICK_SIZE,
    'ytick.labelsize': TICK_SIZE,
    'legend.fontsize': BODY_SIZE,
    'xtick.major.width': TICK_WIDTH,
    'ytick.major.width': TICK_WIDTH,
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'axes.titlecolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'axes.edgecolor': 'black',
    'axes.linewidth': FRAME_WIDTH,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 400,
    'path.simplify': False,
    'agg.path.chunksize': 0,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_style(font_dir=None):
    dirs = [ROOT / 'reviewer_case_study/entropy_analysis/fonts']
    if font_dir is not None:
        dirs.insert(0, Path(font_dir))
    for directory in dirs:
        for pattern in ('*.TTF', '*.ttf'):
            for font in directory.glob(pattern):
                fm.fontManager.addfont(str(font))
    plt.rcParams.update(STYLE_RC)
    return fm.findfont(fm.FontProperties(family='serif'))


def quality_values(method):
    row = DATA[method]
    return np.array([100. * row['correct'] / row['evaluable'],
                     100. * row['matched'] / SELECTED_COUNT])


def distance_values(method):
    row = DATA[method]
    return 100. * np.array(row['distance_correct']) / np.array(row['distance_evaluable'])


def validate_embedded_data():
    for method in METHODS:
        row = DATA[method]
        assert row['evaluable'] + row['unverifiable'] == row['matched']
        assert 0 <= row['correct'] <= row['evaluable'] <= row['matched'] <= SELECTED_COUNT
        assert sum(row['distance_correct']) == row['correct']
        assert sum(row['distance_evaluable']) == row['evaluable']
        assert all(len(row[key]) == len(SEPARATION_GROUPS) for key in
                   ('distance_correct', 'distance_evaluable', 'distance_ci_low', 'distance_ci_high'))
        for metric, value, interval in zip(('precision', 'coverage'), quality_values(method),
                                           (row['precision_ci'], row['coverage_ci'])):
            if not (0 <= interval[0] <= value <= interval[1] <= 100):
                raise ValueError(
                    f'{method}: {metric}={value:.6f}%, but {metric}_ci={interval} '
                    'does not contain that value or is outside [0, 100]. '
                    'CI entries are absolute error-bar endpoints, not bar heights. '
                    'Precision is 100*correct/evaluable; coverage is '
                    '100*matched/SELECTED_COUNT. Check the intended metric and its CI; '
                    'changing CI endpoints alone does not change the plotted mean. '
                    'This is an internal data-consistency check; no external data file is loaded.'
                )
        for value, low, high in zip(distance_values(method), row['distance_ci_low'], row['distance_ci_high']):
            assert (low is None) == (high is None)
            if low is not None:
                assert 0 <= low <= value <= high <= 100


def build_figure():
    fig, axes = plt.subplots(1, 2, figsize=CANVAS_SIZE, facecolor='white')
    a, b = axes
    for ax in axes:
        ax.tick_params(axis='both', direction='out', length=3.4,
                       width=TICK_WIDTH, colors='black', labelsize=TICK_SIZE)
        ax.grid(axis='y', linestyle=':', linewidth=GRID_WIDTH, color='#C6C6C6', zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#000000')
            spine.set_linewidth(FRAME_WIDTH)

    x = np.arange(2)
    width = .32
    for k, (method, color) in enumerate(zip(METHODS, COLORS)):
        values = quality_values(method)
        positions = x + (k - .5) * width
        a.bar(positions, values, width=width, color=color, edgecolor='black',
              linewidth=FRAME_WIDTH, label=method, zorder=3)
        intervals = (DATA[method]['precision_ci'], DATA[method]['coverage_ci'])
        for px, value, (low, high) in zip(positions, values, intervals):
            a.errorbar(px, value, yerr=[[value-low], [high-value]], fmt='none',
                       ecolor='black', elinewidth=ERROR_WIDTH, capsize=5,
                       capthick=TICK_WIDTH, zorder=4)
            a.text(px, high + 2.4, f'{value:.2f}', ha='center', va='bottom',
                   fontsize=TICK_SIZE, color='black')
    a.set_xlim(-.52, 1.52)
    a.set_ylim(0, 118)
    a.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    a.set_xticks(x)
    a.set_xticklabels(['Matching precision', 'Overall coverage'])
    a.set_xlabel('Evaluation metric', fontsize=BODY_SIZE, labelpad=10, color='black')
    a.set_ylabel('Rate (%)', fontsize=BODY_SIZE, labelpad=6, color='black')
    a.set_title('(a) Matching quality', loc='left', fontsize=TITLE_SIZE,
                fontweight='bold', pad=18, color='black')

    for k, (method, color) in enumerate(zip(METHODS, COLORS)):
        row = DATA[method]
        values = distance_values(method)
        b.plot(np.arange(4), values[:4], color=color, linewidth=LINE_WIDTH,
               linestyle=('-', '--')[k], marker=('o', 's')[k],
               markersize=(9, 6.5)[k], markeredgecolor='black',
               markeredgewidth=1.0, label=method, zorder=5)
        for j, (value, low, high) in enumerate(zip(values[:4], row['distance_ci_low'][:4], row['distance_ci_high'][:4])):
            if low is not None:
                b.errorbar(j, value, yerr=[[value-low], [high-value]], fmt='none',
                           ecolor=color, elinewidth=ERROR_WIDTH, capsize=5,
                           capthick=TICK_WIDTH, zorder=4)
    b.set_xlim(-.35, 3.35)
    b.set_ylim(*ROBUSTNESS_YLIMITS)
    b.yaxis.set_major_locator(FixedLocator([90, 92, 94, 96, 98, 100]))
    b.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    b.set_xticks(np.arange(len(DISTANCE_LABELS)))
    # Counts remain in DATA and the source JSON; count pairs at 20pt
    # would overlap on a 12x6 two-panel canvas.
    b.set_xticklabels(DISTANCE_LABELS)
    b.set_xlabel('Agent separation (m)', fontsize=BODY_SIZE, labelpad=10, color='black')
    b.set_ylabel('Matching precision (%)', fontsize=BODY_SIZE, labelpad=6, color='black')
    b.set_title('(b) Matching robustness', loc='left', fontsize=TITLE_SIZE,
                fontweight='bold', pad=18, color='black')

    # Reference margins and panel spacing; reserve the top for the shared legend.
    fig.subplots_adjust(left=.09, right=.975, bottom=.18, top=.79, wspace=.32)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .99),
               ncol=2, frameon=False, fontsize=BODY_SIZE, handlelength=1.4,
               handletextpad=.5, borderaxespad=0, borderpad=0,
               labelspacing=.25, columnspacing=1.5)
    assert tuple(fig.get_size_inches()) == CANVAS_SIZE
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--font-dir', type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    validate_embedded_data()
    font = configure_style(args.font_dir)
    fig = build_figure()
    backup = output / 'style_backups' / datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')

    def replace_preserving_previous(temporary, target):
        if target.exists() and sha256(target) != sha256(temporary):
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup / target.name)
        temporary.replace(target)

    for extension in ('png', 'pdf'):
        target = output / f'{STEM}.{extension}'
        temporary = output / f'.{STEM}.{extension}.tmp'
        kwargs = dict(format=extension, facecolor='white')
        if extension == 'png':
            kwargs['dpi'] = 400
        else:
            kwargs['metadata'] = {'Title': MODEL_TITLE, 'CreationDate': None, 'ModDate': None}
        fig.savefig(temporary, **kwargs)
        replace_preserving_previous(temporary, target)
    plt.close(fig)
    source_run = ROOT / 'reviewer_case_study/matching_analysis/runs/stage2_v2_20261107_003554'
    metadata = dict(
        data_kind='MEASURED_STAGE2_V2_NATIVE_DIAGNOSTIC_REPLAY',
        source_run=str(source_run),
        checkpoint=str(ROOT/'ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth'),
        reference_pickle=str(ROOT/'work_dirs/stage2_v2/eval_boston_20261107_003408_123132_CST/run/results.pkl'),
        statistics_csv=str(source_run/'matching_quality_summary.csv'),
        robustness_csv=str(source_run/'matching_robustness_by_distance.csv'),
        data_embedded_in_script=True, external_measurements_read_at_runtime=False,
        styling_only=False, precision_protocol=PRECISION_PROTOCOL,
        measurements_unchanged=True,
        precision_source_columns=['protocol_correct_count', 'protocol_evaluable_count',
                                  'protocol_precision_ci_low_pct', 'protocol_precision_ci_high_pct'],
        generator_script=str(Path(__file__).resolve()), generator_sha256=sha256(__file__),
        style_reference=str(ROOT/'draw_entropy_performance_conditional_shift10_demo_12x6.py'),
        reference_usage='Visual constants only; no entropy-demo data or coordinate shifts',
        canvas_inches=list(CANVAS_SIZE), width_inches=12, height_inches=6,
        png_pixels=[4800, 2400], png_dpi=400, font=font,
        title_size_pt=TITLE_SIZE, body_size_pt=BODY_SIZE, tick_size_pt=TICK_SIZE,
        visible_suptitle=False, legend_position='top center',
        frame_width_pt=FRAME_WIDTH, bar_edge_width_pt=FRAME_WIDTH,
        tick_width_pt=TICK_WIDTH, curve_width_pt=LINE_WIDTH,
        errorbar_width_pt=ERROR_WIDTH, grid_width_pt=GRID_WIDTH,
        grid_color='#C6C6C6', grid_linestyle=':', colors=list(COLORS),
        robustness_axis_min_pct=ROBUSTNESS_YLIMITS[0], robustness_axis_max_pct=ROBUSTNESS_YLIMITS[1],
        precision_denominator='protocol_correct_count / protocol_evaluable_count; no additional ambiguity exclusion',
        unverifiable_definition='An output match lacks an association at one or both ends under the ordinary project GT protocol',
        ambiguity_caveat='Greedy GT identity assignments can be ambiguous and are not definitive identity ground truth',
        separation_caveat='Existing separation grouping requires a reliable source identity and valid next-frame GT; other sources stay Unknown',
        unknown_separation_display='Omitted from distance panel; retained in embedded data, accounting and overall precision',
        embedded_separation_group_order=list(SEPARATION_GROUPS),
        plotted_separation_groups=list(DISTANCE_LABELS),
        coverage_denominator='matched / all 36330 entropy-triggered selected queries',
        sample_counts_location='Embedded DATA and this source JSON; omitted from axis ticks to avoid overlap',
        bootstrap_replicates=10000, bootstrap_unit='scene', bootstrap_seed=20261106,
        no_ci_at_ge8m='All successes; degenerate percentile bootstrap is not displayed',
        training_overlap_samples=0, training_overlap_scope='Recorded Stage2 training annotations only',
        direct_pickle_hidden_tensor_extraction=False,
        all_selected_query_accounting={method: dict(
            protocol_correct=row['correct'],
            protocol_incorrect=row['evaluable']-row['correct'],
            matched_without_gt_association=row['unverifiable'],
            unmatched=SELECTED_COUNT-row['matched'], selected=SELECTED_COUNT,
            output_identity_association_availability_pct=100.*row['evaluable']/row['matched'])
            for method, row in DATA.items()},
        embedded_counts_and_intervals=DATA,
        png_sha256=sha256(output/f'{STEM}.png'), pdf_sha256=sha256(output/f'{STEM}.pdf'))
    meta_target = output/f'{STEM}_source.json'
    meta_temp = output/f'.{STEM}_source.json.tmp'
    meta_temp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    replace_preserving_previous(meta_temp, meta_target)
    if output == DEFAULT_OUTPUT.resolve():
        root_meta = output.parent/'figure_metadata.json'
        if root_meta.exists() and backup.exists():
            shutil.copy2(root_meta, backup/root_meta.name)
        root_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(f'PNG: {output/STEM}.png')
    print(f'PDF: {output/STEM}.pdf')
    print(f'Canvas: {CANVAS_SIZE}; font: {font}')
    print('Precision: ordinary project GT association; ambiguous assignments retained.')
    for method in METHODS:
        precision, coverage = quality_values(method)
        print(f'{method}: precision={precision:.4f}%; overall coverage={coverage:.4f}%')
    if backup.exists():
        print(f'Previous rendering backup: {backup}')


if __name__ == '__main__':
    main()
