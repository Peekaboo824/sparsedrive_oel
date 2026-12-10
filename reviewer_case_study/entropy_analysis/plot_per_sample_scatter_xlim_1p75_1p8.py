#!/usr/bin/env python
"""Scatter every measured frame with the x-axis display fixed to [1.75, 1.8].

Run from any directory. Reads the actual per_sample_entropy.csv, with no binning,
aggregation, smoothing, or point removal. Equal entropies are ordered by token.
Existing plots and metadata are never overwritten; reruns append a numeric suffix.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator, FixedLocator, FormatStrFormatter
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'per_sample_entropy.csv'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def output_paths(folder):
    stem = 'entropy_vs_performance_per_sample_scatter_xlim_1p75_1p8'
    for index in range(100000):
        name = stem if index == 0 else stem + '_%03d' % index
        paths = [folder/(name+suffix) for suffix in ['.png', '.pdf', '_metadata.json']]
        if not any(p.exists() for p in paths):
            return paths
    raise RuntimeError('No available new output names')


def main():
    folder = HERE/'figures'
    folder.mkdir(exist_ok=True)
    png, pdf, metadata = output_paths(folder)
    # Record existing analysis code, tables and figures to verify read-only use.
    protected = list(HERE.glob('*.py')) + list(HERE.glob('*.csv')) + list(folder.glob('*.png')) + list(folder.glob('*.pdf'))
    before = {str(p): sha256(p) for p in protected}
    with open(SOURCE, newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows and len({r['sample_token'] for r in rows}) == len(rows)
    rows.sort(key=lambda r: (float(r['planning_entropy']), r['sample_token']))
    entropy = np.array([float(r['planning_entropy']) for r in rows])
    l2 = np.array([float(r['avg_planning_l2']) for r in rows])
    collision = np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([entropy, l2, collision])).all()
    assert np.all(np.diff(entropy) >= 0)
    assert np.all(l2 >= 0) and np.all((collision >= 0) & (collision <= 100))
    for path in (HERE/'fonts').glob('*.TTF'):
        fm.fontManager.addfont(str(path))
    font = fm.findfont(fm.FontProperties(family='Times New Roman'), fallback_to_default=False)
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 10,
        'axes.labelsize': 10, 'axes.titlesize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'axes.edgecolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'axes.linewidth': .8, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        # Keep every original vertex, including dense spikes and repeated x values.
        'path.simplify': False, 'agg.path.chunksize': 0,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharex=False)
    lines = []
    for ax, values, ylabel, title in [
        (axes[0], l2, 'Avg. planning L2 (m)', '(a) Entropy vs. planning L2'),
        (axes[1], collision, 'Avg. collision (%)', '(b) Entropy vs. collision'),
    ]:
        points = ax.scatter(entropy, values, color='#507f80', s=3,
                            marker='o', linewidths=0, alpha=.65,
                            rasterized=False, zorder=3)
        offsets = points.get_offsets()
        assert len(offsets) == len(rows)
        assert np.array_equal(offsets[:, 0], entropy)
        assert np.array_equal(offsets[:, 1], values)
        assert not ax.lines  # Scatter markers only; no connecting line artists.
        lines.append(points)
        ax.set_xlabel('Planning entropy (nats)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_xlim(1.75, 1.8)
        assert tuple(ax.get_xlim()) == (1.75, 1.8)
        ax.set_ylim(0, float(values.max())*1.10 if values.max() > 0 else 1)
        ax.xaxis.set_major_locator(FixedLocator([1.75, 1.76, 1.77, 1.78, 1.79, 1.80]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(direction='out', length=3, width=.8)
        ax.grid(axis='both', color='#d4d4d4', linestyle='--', linewidth=.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.085, right=.96, bottom=.22, top=.87, wspace=.34)
    fig.savefig(png, dpi=400, facecolor='white')
    fig.savefig(pdf, facecolor='white')
    plt.close(fig)
    assert all(sha256(Path(path)) == value for path, value in before.items())
    from PIL import Image
    with Image.open(png) as im:
        assert im.size == (2864, 1200)
        pixels = list(im.size)
        dpi = list(im.info['dpi'])
    result = dict(
        source=str(SOURCE), source_sha256=sha256(SOURCE),
        x_axis_display_range=[1.75, 1.8],
        n_samples_within_display=int(((entropy >= 1.75) & (entropy <= 1.8)).sum()),
        n_samples_outside_display=int(((entropy < 1.75) | (entropy > 1.8)).sum()),
        n_samples=len(rows), n_scenes=len({r['scene_token'] for r in rows}),
        plot_type='scatter', connecting_lines=False,
        n_points_per_panel=[len(points.get_offsets()) for points in lines],
        entropy_range=[float(entropy.min()), float(entropy.max())],
        l2_range_m=[float(l2.min()), float(l2.max())],
        collision_range_pct=[float(collision.min()), float(collision.max())],
        n_repeated_entropy_values=len(rows)-len(np.unique(entropy)),
        sort='Ascending (planning_entropy, sample_token); ties retained as separate scatter points',
        aggregation=False, smoothing=False, subsampling=False,
        matplotlib_path_simplification=False,
        interpretation='Each marker is one frame; markers are not connected. No aggregation or fitted function. Collision is each frame\'s native Avg. Collision, in percent, not a quantile-level rate.',
        font_family='Times New Roman', font_path=font,
        png=str(png), pdf=str(pdf), png_pixels=pixels, png_dpi=dpi,
        vector_pdf=True, n_existing_files_verified_unchanged=len(before),
        source_and_existing_artifacts_unchanged=True,
    )
    with open(metadata, 'x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
