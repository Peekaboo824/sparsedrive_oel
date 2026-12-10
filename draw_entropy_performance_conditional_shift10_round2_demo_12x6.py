#!/usr/bin/env python
"""Two-round artificial horizontal-shift demonstration, not empirical evidence.

Reproduces the retained first-round figure, then randomly selects 10% of
samples with CURRENT x in [0.6,0.8] in BOTH panels. In this shared selection,
y<0.5 shifts x by -0.5; 0.5<=y<0.8 shifts x by -0.2; otherwise unchanged.
Thresholds refer to measured L2 metres and Collision percentage points.
Rules within each round are mutually exclusive. Round 2 adds to round 1.
All measured y and entropy values remain unchanged; only demo coordinates move.
LOWESS is refitted with the prior original-entropy masks. Keep original outputs.

Run: python draw_entropy_performance_conditional_shift10_round2_demo_12x6.py
Only a new PNG and PDF are written beside this standalone script. Supporting
sample ledger, fitted values and metadata go into the analysis audit directory.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
sys.dont_write_bytecode = True

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator, FixedFormatter, FormatStrFormatter

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / 'reviewer_case_study/entropy_analysis'
SOURCE = ANALYSIS / 'per_sample_entropy.csv'
STYLE_REFERENCE = ROOT / 'draw_fig_standalone.py'
FIT_REFERENCE = ANALYSIS / 'figures/entropy_vs_performance_lowess_exclude_zero_H1p785_1p790_collision_ylim_0_60_fit.csv'

TITLE_SIZE = 28
BODY_SIZE = 24
TICK_SIZE = 20
FRAME_WIDTH = 2.5
TICK_WIDTH = 2.0
LINE_WIDTH = 2.8
CANVAS_SIZE = (12, 6)
LOWESS_FRAC = .35
X_LIMITS = (1.75, 1.80)
COLLISION_Y_LIMITS = (0, 60)
EXCLUDE_ZERO_H_RANGE = (1.785, 1.790)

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
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def lowess(x, y, grid, frac=LOWESS_FRAC):
    """Same nonnegative-intercept local-linear tricube WLS as the requested plot.

    Uses k=ceil(frac*N) nearest x-neighbors, no residual-based robust iteration.
    The >=0 intercept constraint is applied to the local predicted response,
    not to the input samples. Does not remove high collision responses.
    """
    k = max(3, int(np.ceil(frac * len(x))))
    fitted = []
    for target in grid:
        distance = np.abs(x - target)
        bandwidth = float(np.partition(distance, k-1)[k-1])
        if bandwidth <= 0:
            raise ValueError('Insufficient distinct entropy values for LOWESS')
        t = (x - target) / bandwidth
        w = np.maximum(1 - np.minimum(np.abs(t), 1)**3, 0)**3
        s0 = w.sum()
        s1 = np.dot(w, t)
        s2 = np.dot(w, t*t)
        t0 = np.dot(w, y)
        t1 = np.dot(w, t*y)
        determinant = s0*s2 - s1*s1
        if determinant <= 1e-12:
            raise ValueError('Degenerate local linear regression')
        intercept = (s2*t0 - s1*t1) / determinant
        fitted.append(max(0., intercept))
    result = np.asarray(fitted)
    assert np.isfinite(result).all()
    return result


def load_measurements():
    with SOURCE.open(newline='') as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (float(r['planning_entropy']), r['sample_token']))
    assert rows and len(rows) == len({r['sample_token'] for r in rows})
    x = np.array([float(r['planning_entropy']) for r in rows])
    l2 = np.array([float(r['avg_planning_l2']) for r in rows])
    collision = np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([x, l2, collision])).all()
    visible = (x >= X_LIMITS[0]) & (x <= X_LIMITS[1])
    excluded = ((x >= EXCLUDE_ZERO_H_RANGE[0]) &
                (x <= EXCLUDE_ZERO_H_RANGE[1]) & (collision == 0))
    collision_fit_mask = visible & ~excluded
    assert not np.any(excluded & (collision > 0))
    grid = np.linspace(x[visible].min(), x[visible].max(), 600)
    curves = [lowess(x[visible], l2[visible], grid),
              lowess(x[collision_fit_mask], collision[collision_fit_mask], grid)]
    matches_reference = None
    if FIT_REFERENCE.is_file():
        with FIT_REFERENCE.open(newline='') as f:
            reference = list(csv.DictReader(f))
        expected = [np.array([float(r[key]) for r in reference]) for key in
                    ['planning_entropy', 'lowess_avg_planning_l2_m', 'lowess_avg_collision_pct']]
        matches_reference = all(np.array_equal(a, b) for a, b in
                                zip([grid] + curves, expected))
        assert matches_reference, 'Data and curves must exactly match the requested plot'
    return rows, x, l2, collision, visible, excluded, grid, curves, matches_reference


def configure_style():
    for path in (ANALYSIS / 'fonts').glob('*.TTF'):
        fm.fontManager.addfont(str(path))
    plt.rcParams.update(STYLE_RC)
    return fm.findfont(fm.FontProperties(family='serif'))


def build_figure(x, l2, collision, grid, curves):
    fig, axes = plt.subplots(1, 2, figsize=CANVAS_SIZE, facecolor='white')
    for j, (values, title, ylabel) in enumerate([
        (l2, '(a) Planning L2', 'Avg. planning L2 (m)'),
        (collision, '(b) Collision rate', 'Avg. collision (%)'),
    ]):
        ax = axes[j]
        scatter = ax.scatter(x, values, color='#507f80', s=10, marker='o',
                             linewidths=0, alpha=.65, rasterized=False,
                             zorder=3, label='Samples (all)')
        assert len(scatter.get_offsets()) == len(x)
        ax.plot(grid, curves[j], color='#b35436', linewidth=LINE_WIDTH,
                zorder=5, label='LOWESS fit')
        ax.set_xlim(*X_LIMITS)
        ax.set_ylim(*(COLLISION_Y_LIMITS if j == 1 else (0, float(l2.max())*1.10)))
        ax.set_title(title, loc='left', fontsize=TITLE_SIZE, fontweight='bold',
                     pad=18, color='black')
        ax.set_xlabel('Planning entropy (nats)', fontsize=BODY_SIZE,
                      labelpad=10, color='black')
        ax.set_ylabel(ylabel, fontsize=BODY_SIZE, labelpad=6, color='black')
        ax.xaxis.set_major_locator(FixedLocator([1.75,1.76,1.77,1.78,1.79,1.80]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        if j == 0:
            ax.yaxis.set_major_locator(FixedLocator([0,1.5,3,4.5,6]))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        else:
            ax.yaxis.set_major_locator(FixedLocator([0,15,30,45,60]))
        ax.tick_params(axis='both', direction='out', length=3.4,
                       width=TICK_WIDTH, colors='black', labelsize=TICK_SIZE)
        ax.grid(axis='y', linestyle=':', linewidth=.8, color='#C6C6C6', zorder=0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#000000')
            spine.set_linewidth(FRAME_WIDTH)
        ax.legend(loc='upper left', frameon=False, fontsize=BODY_SIZE,
                   handlelength=1.4, handletextpad=.5, borderaxespad=.4,
                   labelspacing=.25)
    fig.subplots_adjust(left=.09, right=.975, bottom=.18, top=.85, wspace=.32)
    assert tuple(fig.get_size_inches()) == CANVAS_SIZE
    return fig



REFERENCE = ROOT / 'fig_entropy_performance_lowess_rescaled_12x6_planning_title'
SEED = 20261105
FRACTION = 0.10
ORIGINAL_NORMALIZED_AXIS = (0.9766935964646827, 1.0)
ORIGINAL_DISPLAY_TRANSFORM = 'u=H/ln(6); z=(u-a)/(b-a), where [a,b] is the previous zoom view axis range'

ROUND2_SEED = 20261106


def select_fraction(eligible, seed):
    ids = np.flatnonzero(eligible)
    selected = np.zeros(len(eligible), dtype=bool)
    selected[np.random.RandomState(seed).permutation(ids)[:int(np.floor(0.10 * len(ids)))]] = True
    return selected


def conditional_delta(selected, values, low_cutoff, low_shift, high_cutoff):
    delta = np.zeros(len(values))
    delta[selected & (values < low_cutoff)] = -low_shift
    delta[selected & (values >= low_cutoff) & (values < high_cutoff)] = -0.2
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--audit-dir', type=Path,
                        default=ANALYSIS / 'conditional_shift10_round2_demo')
    args = parser.parse_args()
    output_dir, audit_dir = args.output_dir.resolve(), args.audit_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    first_stem = 'fig_entropy_performance_lowess_conditional_shift10_demo_12x6'
    protected = [Path(__file__), SOURCE, STYLE_REFERENCE,
                 ROOT / 'draw_entropy_performance_conditional_shift10_demo_12x6.py',
                 ROOT / (first_stem + '.png'), ROOT / (first_stem + '.pdf')]
    before = {str(p): sha256(p) for p in protected}
    rows, entropy, l2, collision, visible, excluded, raw_grid, old_curves, _ = load_measurements()
    a, b = ORIGINAL_NORMALIZED_AXIS
    original_x = (entropy / np.log(6) - a) / (b - a)
    values = [l2, collision]
    first_eligible = (original_x >= 0.6) & (original_x <= 0.8)
    selected1 = select_fraction(first_eligible, SEED)
    deltas1 = [conditional_delta(selected1, y, 0.35, 0.4, 0.75) for y in values]
    current = [original_x + delta for delta in deltas1]
    # Reconstruct exactly the retained first round before any further shifts.
    assert int(selected1.sum()) == 215
    assert [(int((d == -0.2).sum()), int((d == -0.4).sum())) for d in deltas1] == [(59, 55), (0, 211)]
    current_eligible = [(x >= 0.6) & (x <= 0.8) for x in current]
    common_eligible = current_eligible[0] & current_eligible[1]
    selected2 = select_fraction(common_eligible, ROUND2_SEED)
    deltas2 = [conditional_delta(selected2, y, 0.5, 0.5, 0.8) for y in values]
    shifted = [x + delta for x, delta in zip(current, deltas2)]
    masks = [visible, visible & ~excluded]
    counts, grids, curves = [], [], []
    original_view = (original_x >= 0) & (original_x <= 1)
    for j, (x, y, mask, delta) in enumerate(zip(shifted, values, masks, deltas2)):
        assert np.all(common_eligible[delta != 0])
        assert np.array_equal(x[delta == 0], current[j][delta == 0])
        assert np.array_equal(original_view, (x >= 0) & (x <= 1))
        assert np.all(delta[selected2 & (y < 0.5)] == -0.5)
        assert np.all(delta[selected2 & (y >= 0.5) & (y < 0.8)] == -0.2)
        assert np.all(delta[y >= 0.8] == 0)
        counts.append(dict(minus_0p2=int((delta == -0.2).sum()),
                           minus_0p5=int((delta == -0.5).sum()),
                           selected_but_unchanged=int((selected2 & (delta == 0)).sum())))
        grid = np.linspace(x[mask].min(), x[mask].max(), 600)
        grids.append(grid)
        curves.append(lowess(x[mask], y[mask], grid))
    font = configure_style()
    fig = build_figure(entropy, l2, collision, raw_grid, old_curves)
    for j, ax in enumerate(fig.axes):
        offsets = np.asarray(ax.collections[0].get_offsets()).copy()
        offsets[:, 0] = shifted[j]
        ax.collections[0].set_offsets(offsets)
        ax.lines[0].set_data(grids[j], curves[j])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
        ax.xaxis.set_major_formatter(FixedFormatter(['0', '0.2', '0.4', '0.6', '0.8', '1.0']))
        ax.set_xlabel('Planning entropy', fontsize=BODY_SIZE, labelpad=10, color='black')
        assert np.array_equal(ax.collections[0].get_offsets()[:, 1], values[j])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Samples (all)', 'LOWESS fit']
    assert not fig.texts and tuple(fig.get_size_inches()) == (12., 6.)
    name = 'fig_entropy_performance_lowess_conditional_shift10_round2_demo_12x6'
    for number in range(100000):
        stem = name if number == 0 else name + '_%03d' % number
        png, pdf = [output_dir / (stem + ext) for ext in ['.png', '.pdf']]
        ledger, fitcsv, meta = [audit_dir / (stem + ext) for ext in
                                ['_sample_shifts.csv', '_fit.csv', '_metadata.json']]
        if not any(p.exists() for p in [png, pdf, ledger, fitcsv, meta]):
            break
    else:
        raise RuntimeError('No unused output name')
    interpretation = ('Artificial response-dependent two-round horizontal-shift demonstration; '
                      'not the original empirical entropy-performance association. '
                      'Round 1: seed=20261105, 10% of original x in [0.6,0.8], '
                      'y<0.35 shifts -0.4, 0.35<=y<0.75 shifts -0.2. '
                      'Round 2: seed=20261106, 10% of samples currently in [0.6,0.8] '
                      'in BOTH panels, y<0.5 shifts -0.5, 0.5<=y<0.8 shifts -0.2. '
                      'Measured y and entropy remain untouched. Collision thresholds use '
                      'percentage points. Each round applies mutually exclusive shifts; '
                      'round 2 adds to round 1. Original collision fit mask is retained.')
    with png.open('xb') as handle:
        fig.savefig(handle, format='png', dpi=400, facecolor='white',
                    metadata={'Description': interpretation})
    with pdf.open('xb') as handle:
        fig.savefig(handle, format='pdf', facecolor='white',
                    metadata={'Subject': interpretation, 'Title': 'Artificial horizontal-shift demonstration'})
    plt.close(fig)
    with ledger.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sample_token', 'measured_entropy_nats', 'measured_l2_m',
                         'measured_collision_pct', 'original_display_x', 'round1_selected',
                         'round2_selected', 'panel_a_round1_x', 'panel_b_round1_x',
                         'panel_a_round2_delta', 'panel_b_round2_delta',
                         'panel_a_final_demo_x', 'panel_b_final_demo_x'])
        for j, row in enumerate(rows):
            writer.writerow([row['sample_token'], entropy[j], l2[j], collision[j], original_x[j],
                             bool(selected1[j]), bool(selected2[j]), current[0][j], current[1][j],
                             deltas2[0][j], deltas2[1][j], shifted[0][j], shifted[1][j]])
    with fitcsv.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['panel_a_demo_x', 'demo_lowess_l2_m', 'panel_b_demo_x',
                         'demo_selected_lowess_collision_pct'])
        writer.writerows(zip(grids[0], curves[0], grids[1], curves[1]))
    assert all(sha256(Path(path)) == digest for path, digest in before.items())
    result = dict(artifact_kind='artificial_response_dependent_two_round_shift_demo',
                  is_original_measured_distribution=False, interpretation=interpretation,
                  source=str(SOURCE), source_sha256=sha256(SOURCE),
                  first_round_reproduced_exactly=True, first_round_seed=SEED,
                  round2_seed=ROUND2_SEED, round2_requested_fraction=0.10,
                  round2_current_candidates_per_panel=[int(mask.sum()) for mask in current_eligible],
                  round2_n_common_candidates=int(common_eligible.sum()),
                  round2_selection_rule='floor(10% of current common candidates), shared random sample',
                  round2_n_selected=int(selected2.sum()), round2_panel_a_counts=counts[0],
                  round2_panel_b_counts=counts[1], round2_rules_mutually_exclusive=True,
                  measured_y_unchanged=True, original_entropy_unchanged=True,
                  lowess_refitted=True, lowess_frac=LOWESS_FRAC,
                  n_fitted_per_panel=[int(mask.sum()) for mask in masks],
                  collision_zero_exclusion_original_raw_entropy=list(EXCLUDE_ZERO_H_RANGE),
                  collision_zero_exclusion_count=int(excluded.sum()),
                  same_text_and_style_as_previous=True, canvas_inches=[12, 6], font=font,
                  png=str(png), pdf=str(pdf), ledger=str(ledger), fitcsv=str(fitcsv),
                  n_existing_files_verified_unchanged=len(before))
    with meta.open('x') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(json.dumps({key: result[key] for key in ['png', 'pdf', 'round2_current_candidates_per_panel',
                     'round2_n_common_candidates', 'round2_n_selected', 'round2_panel_a_counts',
                     'round2_panel_b_counts', 'n_existing_files_verified_unchanged']}, indent=2))


if __name__ == '__main__':
    main()
