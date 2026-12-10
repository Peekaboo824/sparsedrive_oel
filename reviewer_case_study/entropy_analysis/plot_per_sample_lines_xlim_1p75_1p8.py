#!/usr/bin/env python
"""Plot every measured frame with the x-axis display fixed to [1.75, 1.8].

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
from matplotlib.ticker import MaxNLocator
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
    stem = 'entropy_vs_performance_per_sample_lines_xlim_1p75_1p8'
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
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharex=True)
    lines = []
    for ax, values, ylabel, title in [
        (axes[0], l2, 'Avg. planning L2 (m)', '(a) Entropy vs. planning L2'),
        (axes[1], collision, 'Avg. collision (%)', '(b) Entropy vs. collision'),
    ]:
        line, = ax.plot(entropy, values, color='#507f80', linewidth=.45,
                        marker='o', markersize=1.25, markeredgewidth=0,
                        markevery=1, rasterized=False, zorder=3)
        assert len(line.get_xdata()) == len(rows)
        assert np.array_equal(line.get_xdata(), entropy)
        assert np.array_equal(line.get_ydata(), values)
        lines.append(line)
        ax.set_xlabel('Planning entropy (nats)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_xlim(1.75, 1.8)
        assert tuple(ax.get_xlim()) == (1.75, 1.8)
        ax.set_ylim(0, float(values.max())*1.10 if values.max() > 0 else 1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(direction='out', length=3, width=.8)
        ax.grid(axis='both', color='#d4d4d4', linestyle='--', linewidth=.6)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.87, wspace=.34)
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
        n_points_per_panel=[len(line.get_xdata()) for line in lines],
        entropy_range=[float(entropy.min()), float(entropy.max())],
        l2_range_m=[float(l2.min()), float(l2.max())],
        collision_range_pct=[float(collision.min()), float(collision.max())],
        n_repeated_entropy_values=len(rows)-len(np.unique(entropy)),
        sort='Ascending (planning_entropy, sample_token); ties retained and connected vertically',
        aggregation=False, smoothing=False, subsampling=False,
        matplotlib_path_simplification=False,
        interpretation='Each marker is one frame. Lines connect entropy-sorted frames, not consecutive times or a fitted function. Collision is each frame\'s native Avg. Collision, in percent, not a quantile-level rate.',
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
