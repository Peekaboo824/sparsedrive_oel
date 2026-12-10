#!/usr/bin/env python
"""Reproducible response-dependent horizontal-shift demonstration.

Start from the ORIGINAL planning_title figure, not the prior shifted figure.
Randomly select floor(10% * N) original display-x samples in [0.6, 0.8].
Use the same selected tokens in both panels, then independently apply:
  measured y < 0.35: x -= 0.4;
  0.35 <= measured y < 0.75: x -= 0.2;
  measured y >= 0.75: unchanged.
Collision y uses percentage points, as on the reference figure.
The two cases are mutually exclusive; shifts are never cumulative.

Measured values are retained. These artificial x coordinates and response-
dependent refits are illustrative and cannot establish empirical association.
This file includes all plotting helpers and coordinate constants; no other
draw_entropy_performance scripts or old figure metadata are needed.
Requires the original per_sample_entropy.csv and NumPy/Matplotlib.
Use --output-dir to write new results to a separate directory.
Existing outputs remain unchanged. Creates new PNG/PDF, ledger, fit CSV,
metadata and NOTE. No training code or model weights are loaded or edited.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    protected = [Path(__file__), SOURCE]
    protected += [p for p in [FIT_REFERENCE, STYLE_REFERENCE] if p.is_file()]
    hashes = {str(p): sha256(p) for p in protected}
    reference = dict(original_normalized_axis=list(ORIGINAL_NORMALIZED_AXIS),
                     transform=ORIGINAL_DISPLAY_TRANSFORM)
    a, b = ORIGINAL_NORMALIZED_AXIS
    rows, entropy, l2, collision, visible, excluded, raw_grid, old_curves, _ = load_measurements()
    original_x = (entropy / np.log(6) - a) / (b - a)
    candidates = np.flatnonzero((original_x >= 0.6) & (original_x <= 0.8))
    n_selected = int(np.floor(FRACTION * len(candidates)))
    selected = np.zeros(len(rows), dtype=bool)
    selected[np.random.RandomState(SEED).permutation(candidates)[:n_selected]] = True
    responses = [l2, collision]
    masks = [visible, visible & ~excluded]
    shifted, deltas, grids, curves, counts = [], [], [], [], []
    for values, mask in zip(responses, masks):
        displacement = np.zeros(len(rows))
        displacement[selected & (values < 0.35)] = -0.4
        displacement[selected & (values >= 0.35) & (values < 0.75)] = -0.2
        moved_x = original_x + displacement
        moved = displacement != 0
        assert np.all(selected[moved])
        assert np.array_equal(moved_x[~moved], original_x[~moved])
        assert np.array_equal((original_x >= 0) & (original_x <= 1),
                              (moved_x >= 0) & (moved_x <= 1))
        assert np.all(displacement[selected & (values < 0.35)] == -0.4)
        assert np.all(displacement[selected & (values >= 0.35) & (values < 0.75)] == -0.2)
        assert np.all(displacement[values >= 0.75] == 0)
        grid = np.linspace(moved_x[mask].min(), moved_x[mask].max(), 600)
        curves.append(lowess(moved_x[mask], values[mask], grid))
        shifted.append(moved_x)
        deltas.append(displacement)
        grids.append(grid)
        counts.append(dict(minus_0p2=int((displacement == -0.2).sum()),
                           minus_0p4=int((displacement == -0.4).sum()),
                           selected_but_unchanged=int((selected & ~moved).sum()),
                           all_unchanged=int((~moved).sum())))
    font = configure_style()
    fig = build_figure(entropy, l2, collision, raw_grid, old_curves)
    for index, ax in enumerate(fig.axes):
        points = ax.collections[0]
        offsets = np.asarray(points.get_offsets()).copy()
        offsets[:, 0] = shifted[index]
        points.set_offsets(offsets)
        ax.lines[0].set_data(grids[index], curves[index])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_locator(FixedLocator(np.linspace(0, 1, 6)))
        ax.xaxis.set_major_formatter(FixedFormatter(['0', '0.2', '0.4', '0.6', '0.8', '1.0']))
        ax.set_xlabel('Planning entropy', fontsize=BODY_SIZE, labelpad=10, color='black')
        assert np.array_equal(points.get_offsets()[:, 1], responses[index])
        assert np.array_equal(points.get_offsets()[:, 0], shifted[index])
        assert np.array_equal(ax.lines[0].get_ydata(), curves[index])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Samples (all)', 'LOWESS fit']
    assert not fig.texts and tuple(fig.get_size_inches()) == (12., 6.)
    name = 'fig_entropy_performance_lowess_conditional_shift10_demo_12x6'
    for number in range(100000):
        stem = name if number == 0 else name + '_%03d' % number
        png, pdf, ledger, fitcsv, meta, note = [output_dir / (stem + suffix) for suffix in
            ['.png', '.pdf', '_sample_shifts.csv', '_fit.csv', '_metadata.json', '_NOTE.txt']]
        if not any(p.exists() for p in [png, pdf, ledger, fitcsv, meta, note]):
            break
    else:
        raise RuntimeError('No unused output name')
    with png.open('xb') as handle:
        fig.savefig(handle, format='png', dpi=400, facecolor='white')
    with pdf.open('xb') as handle:
        fig.savefig(handle, format='pdf', facecolor='white')
    plt.close(fig)
    with ledger.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['sample_token', 'scene_token', 'measured_entropy_nats',
                         'original_rescaled_display_x', 'random_10pct_selected',
                         'measured_l2_m', 'measured_collision_pct',
                         'panel_a_demo_x', 'panel_a_x_delta', 'panel_b_demo_x', 'panel_b_x_delta',
                         'retained_in_l2_fit', 'retained_in_collision_fit', 'artifact_kind'])
        for j, row in enumerate(rows):
            writer.writerow([row['sample_token'], row['scene_token'], entropy[j], original_x[j],
                             bool(selected[j]), l2[j], collision[j], shifted[0][j], deltas[0][j],
                             shifted[1][j], deltas[1][j], bool(masks[0][j]), bool(masks[1][j]),
                             'artificial_response_dependent_shift_demo'])
    with fitcsv.open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['panel_a_demo_x', 'demo_lowess_l2_m', 'panel_b_demo_x',
                         'demo_selected_lowess_collision_pct'])
        writer.writerows(zip(grids[0], curves[0], grids[1], curves[1]))
    assert all(sha256(Path(path)) == digest for path, digest in hashes.items())
    note_text = (
        'ILLUSTRATIVE RESPONSE-DEPENDENT HORIZONTAL-SHIFT DEMONSTRATION\n'
        'Not the original measured entropy-performance distribution.\n'
        'Original display x in [0.6,0.8]: randomly select floor(10% * N) tokens once.\n'
        'Within that shared selection, evaluate each panel separately: y<0.35 shifts x by -0.4;\n'
        '0.35<=y<0.75 shifts x by -0.2; y>=0.75 is unchanged. Shifts are not cumulative.\n'
        'Collision thresholds are percentage points; L2 thresholds are metres.\n'
        'Measured y and original entropy values are untouched. Panel x values can differ.\n'
        'LOWESS is refitted to artificially shifted x, using the prior fit masks unchanged.\n'
        'The Collision fit still excludes zeros for original raw H in [1.785,1.790].\n'
        'Response-dependent shifts alter apparent association; this demo cannot be used as empirical evidence.\n'
        'Original data, code, weights, statistics and figures are unchanged.\n')
    with note.open('x') as handle:
        handle.write(note_text)
    result = dict(artifact_kind='artificial_response_dependent_shift_demo',
                  is_original_measured_distribution=False, source=str(SOURCE),
                  source_sha256=sha256(SOURCE), reference_figure=str(REFERENCE.with_suffix('.png')),
                  n_samples=len(rows), eligible_original_x_interval=[0.6, 0.8],
                  n_candidates=len(candidates), random_seed=SEED, random_generator='numpy.random.RandomState',
                  requested_selection_fraction=FRACTION, selection_count_rule='floor(0.10*N)',
                  n_selected=int(selected.sum()), same_random_selection_for_both_panels=True,
                  per_panel_shifts_depend_on_measured_y=True,
                  rules=[dict(y_less_than=0.35, delta_x=-0.4),
                         dict(y_at_least=0.35, y_less_than=0.75, delta_x=-0.2)],
                  cumulative_shifts=False, panel_a_counts=counts[0], panel_b_counts=counts[1],
                  threshold_units=dict(panel_a='metres', panel_b='percentage points'),
                  measured_y_unchanged=True, original_entropy_unchanged=True,
                  original_display_transform=reference['transform'], original_normalized_axis=[a, b],
                  lowess_refitted=True, lowess_frac=LOWESS_FRAC, robust_iterations=0,
                  n_fitted_per_panel=[int(mask.sum()) for mask in masks],
                  prior_collision_fit_exclusion=dict(raw_entropy_interval=list(EXCLUDE_ZERO_H_RANGE),
                      collision_equals_zero=True, n_excluded=int(excluded.sum()),
                      recomputed_from_shifted_x=False),
                  same_text_and_style_as_original=True, canvas_inches=[12, 6], font=font,
                  zero_padding=False, x_axis=[0, 1], collision_y_axis_pct=list(COLLISION_Y_LIMITS),
                  png=str(png), pdf=str(pdf), sample_shift_ledger=str(ledger),
                  demo_fit_csv=str(fitcsv), artifact_note=str(note), interpretation=note_text,
                  n_existing_files_verified_unchanged=len(hashes))
    with meta.open('x') as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
    print(json.dumps({key: result[key] for key in ['png', 'pdf', 'n_candidates', 'n_selected',
                     'panel_a_counts', 'panel_b_counts', 'n_existing_files_verified_unchanged']}, indent=2))


if __name__ == '__main__':
    main()
