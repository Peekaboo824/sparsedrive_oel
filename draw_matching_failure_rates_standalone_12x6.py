#!/usr/bin/env python
"""Plot two measured matching-failure-rate comparisons using embedded data.

Run: python draw_matching_failure_rates_standalone_12x6.py
Requires NumPy and Matplotlib; no CSV, checkpoint, inference or other script
is loaded. Outputs separate Duplicate Match Rate and Empty-match Rate figures
as vector PDF and 400-DPI PNG, plus the plotted statistics as CSV/JSON.

Source: Stage2-v2 frozen native diagnostic replay, not an adapted OEL checkpoint.
Counts/CIs are copied from the existing run's matching_quality_summary.csv.
Duplicate rate counts reused destination detections / distinct used destination
detections, with destinations distinguished by frame and query ID. Empty rate
counts frames with no accepted model match / matching-triggered real-next frames.
Neither metric requires GT identity verification or excludes ambiguous identities.
Intervals: existing 10,000 scene-cluster bootstrap draws, seed 20261106.
"""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'reviewer_case_study/matching_analysis/figures'
METHODS = ('Nearest Neighbor', 'Hungarian')
COLORS = ('#7D94A6', '#5E9D92')
CANVAS_SIZE = (12, 6)
TITLE_SIZE, BODY_SIZE, TICK_SIZE = 28, 24, 20
FRAME_WIDTH, TICK_WIDTH = 2.5, 2.0

# Rates are calculated from these counts; CI entries are absolute percentages,
# not error magnitudes. Changing a CI does not change a bar's height.
DATA = {
    'Nearest Neighbor': {
        'duplicate_detections': 1530, 'unique_used_detections': 18145,
        'duplicate_ci': (7.303293265323982, 9.672544986315916),
        'empty_frames': 86, 'triggered_frames': 3633,
        'empty_ci': (1.4843218531875, 3.4406826314340764),
    },
    'Hungarian': {
        'duplicate_detections': 0, 'unique_used_detections': 18353,
        'duplicate_ci': (0.0, 0.0),
        'empty_frames': 86, 'triggered_frames': 3633,
        'empty_ci': (1.4843218531875, 3.4406826314340764),
    },
}
METRICS = {
    'duplicate_match_rate': {
        'title': 'Duplicate match rate', 'ylabel': 'Duplicate match rate (%)',
        'numerator': 'duplicate_detections', 'denominator': 'unique_used_detections',
        'ci': 'duplicate_ci', 'ylim': (0, 12), 'ticks': [0, 2, 4, 6, 8, 10, 12],
        'definition': 'Destination detections matched by >=2 sources / distinct used destination detections',
    },
    'empty_match_rate': {
        'title': 'Empty-match rate', 'ylabel': 'Empty-match rate (%)',
        'numerator': 'empty_frames', 'denominator': 'triggered_frames',
        'ci': 'empty_ci', 'ylim': (0, 5), 'ticks': [0, 1, 2, 3, 4, 5],
        'definition': 'Matching-triggered real-next frames with zero accepted matches / all matching-triggered real-next frames',
    },
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure_style(font_dir=None):
    directories = [ROOT / 'reviewer_case_study/entropy_analysis/fonts']
    if font_dir is not None:
        directories.insert(0, font_dir)
    for directory in directories:
        for pattern in ('*.TTF', '*.ttf'):
            for font in directory.glob(pattern):
                fm.fontManager.addfont(str(font))
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': BODY_SIZE, 'axes.titlesize': TITLE_SIZE,
        'axes.labelsize': BODY_SIZE, 'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE, 'legend.fontsize': BODY_SIZE,
        'axes.linewidth': FRAME_WIDTH, 'xtick.major.width': TICK_WIDTH,
        'ytick.major.width': TICK_WIDTH, 'text.color': 'black',
        'axes.labelcolor': 'black', 'axes.titlecolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black', 'axes.edgecolor': 'black',
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400,
        'path.simplify': False, 'agg.path.chunksize': 0,
    })
    return fm.findfont(fm.FontProperties(family='serif'))


def metric_row(stem, method):
    spec, data = METRICS[stem], DATA[method]
    numerator, denominator = data[spec['numerator']], data[spec['denominator']]
    if denominator <= 0 or not 0 <= numerator <= denominator:
        raise ValueError(f'{method} {stem}: invalid counts {numerator}/{denominator}')
    value = 100. * numerator / denominator
    low, high = data[spec['ci']]
    if not 0 <= low <= value <= high <= 100:
        raise ValueError(f'{method} {stem}: CI [{low}, {high}] must contain rate {value}%')
    return dict(metric=stem, strategy=method, numerator=numerator,
                denominator=denominator, rate_pct=value, ci_low_pct=low, ci_high_pct=high)


def build_figure(stem):
    spec = METRICS[stem]
    fig, ax = plt.subplots(figsize=CANVAS_SIZE, facecolor='white')
    ax.set_axisbelow(True)
    ax.grid(axis='y', linestyle=':', linewidth=.8, color='#C6C6C6')
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(FRAME_WIDTH)
    ax.tick_params(axis='both', direction='out', length=3.4, width=TICK_WIDTH,
                   colors='black', labelsize=TICK_SIZE)
    for x, (method, color) in enumerate(zip(METHODS, COLORS)):
        row = metric_row(stem, method)
        value, low, high = row['rate_pct'], row['ci_low_pct'], row['ci_high_pct']
        ax.bar(x, value, width=.5, color=color, edgecolor='black',
               linewidth=FRAME_WIDTH, zorder=3)
        # Hungarian's zero duplicate rate is structural, from the one-to-one
        # constraint. Avoid presenting its degenerate bootstrap as uncertainty.
        if high > low:
            ax.errorbar(x, value, yerr=[[value-low], [high-value]], fmt='none',
                        ecolor='black', elinewidth=TICK_WIDTH, capsize=5,
                        capthick=TICK_WIDTH, zorder=4)
        else:
            ax.plot([x-.25, x+.25], [value, value], color='black',
                    linewidth=FRAME_WIDTH, zorder=4)
        ax.text(x, high+.035*spec['ylim'][1], f'{value:.2f}%',
                ha='center', va='bottom', fontsize=TICK_SIZE, color='black')
    ax.set_xlim(-.7, 1.7)
    ax.set_ylim(*spec['ylim'])
    ax.yaxis.set_major_locator(FixedLocator(spec['ticks']))
    ax.set_xticks(np.arange(len(METHODS)))
    ax.set_xticklabels(METHODS)
    ax.set_xlabel('Matching strategy', fontsize=BODY_SIZE, labelpad=10)
    ax.set_ylabel(spec['ylabel'], fontsize=BODY_SIZE, labelpad=6)
    ax.set_title(spec['title'], loc='left', fontsize=TITLE_SIZE, fontweight='bold', pad=18)
    fig.subplots_adjust(left=.13, right=.975, bottom=.20, top=.85)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--font-dir', type=Path)
    args = parser.parse_args()
    rows = [metric_row(stem, method) for stem in METRICS for method in METHODS]
    font = configure_style(args.font_dir)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    backup = output/'style_backups'/('failure_rates_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))

    def replace(temporary, target):
        if target.exists() and sha256(target) != sha256(temporary):
            backup.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup/target.name)
        temporary.replace(target)

    hashes = {}
    for stem in METRICS:
        fig = build_figure(stem)
        for extension in ('png', 'pdf'):
            target = output/f'{stem}.{extension}'
            temporary = output/f'.{stem}.{extension}.tmp'
            options = dict(format=extension, facecolor='white')
            if extension == 'png':
                options['dpi'] = 400
            else:
                options['metadata'] = {'Title': METRICS[stem]['title'], 'CreationDate': None, 'ModDate': None}
            fig.savefig(temporary, **options)
            replace(temporary, target)
            hashes[target.name] = sha256(target)
            print(target)
        plt.close(fig)
    csv_temp = output/'.matching_failure_rates_summary.csv.tmp'
    with csv_temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    replace(csv_temp, output/'matching_failure_rates_summary.csv')
    metadata = dict(
        source_run=str(ROOT/'reviewer_case_study/matching_analysis/runs/stage2_v2_20261107_003554'),
        source_csv_reference_only='matching_quality_summary.csv',
        source_kind='MEASURED_STAGE2_V2_FROZEN_NATIVE_DIAGNOSTIC_REPLAY',
        embedded_data=DATA, metric_definitions=METRICS, plotted_statistics=rows,
        external_measurements_read_at_runtime=False, gt_identity_required=False,
        scene_count=94, validation_frames=3727, matching_triggered_real_next_frames=3633,
        boundary_self_copy_frames_excluded=94,
        bootstrap_unit='scene', bootstrap_replicates=10000, bootstrap_seed=20261106,
        zero_duplicate_ci_note='Hungarian duplicate rate is zero by its one-to-one constraint; degenerate CI omitted',
        canvas_inches=CANVAS_SIZE, png_pixels=[4800, 2400], png_dpi=400,
        font=font, title_pt=TITLE_SIZE, body_pt=BODY_SIZE, ticks_pt=TICK_SIZE,
        frame_pt=FRAME_WIDTH, tick_and_errorbar_pt=TICK_WIDTH, colors=COLORS,
        generator=str(Path(__file__).resolve()), generator_sha256=sha256(__file__),
        output_sha256=hashes)
    json_temp = output/'.matching_failure_rates_source.json.tmp'
    json_temp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    replace(json_temp, output/'matching_failure_rates_source.json')
    for row in rows:
        print(f"{row['metric']} / {row['strategy']}: {row['numerator']}/{row['denominator']} = {row['rate_pct']:.6f}%")


if __name__ == '__main__':
    main()
