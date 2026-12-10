#!/usr/bin/env python
"""Standalone four-panel OEL-AD figure with all plotted data embedded below.

Requirements: Python 3, NumPy and Matplotlib only.
    pip install numpy matplotlib
Run from any directory:
    python draw_fig_standalone.py

PNG and PDF are written beside this script by default. Existing files are
never overwritten: repeated runs append _001, _002, and so on. Use
--output-dir to choose another directory. This file reads no project scripts,
CSV/pickle/checkpoint files, configuration files or source images.

Typography follows draw_efficiency_fig.py: Times New Roman, 28 pt titles,
24 pt body text and 20 pt ticks, with 2.5 pt subplot frames. The four panels
use a 24-by-6-inch canvas. DejaVu Serif is the fallback if Times is unavailable.

Data scope (not printed on the figure): panels a-c use 3,159 matched Boston
validation frames; Source is a Singapore training-scene reference. Panel d
uses 3 training pairs / 8 native Evo matches and displays Detection, not Map.
Norm color is logarithmic; cosine is the mean of the three pair-level cosines.
None denotes an absent gradient; N/A denotes an undefined cosine.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.text import Text

TITLE_SIZE = 28
BODY_SIZE = 24
TICK_SIZE = 20
FRAME_WIDTH = 2.5
TICK_WIDTH = 2.0
SERIF = 'serif'

# 1. Embedded styles and data: array order is All, Straight, Curved, Intersection.


STYLE_RC = {'font.family': 'serif',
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
 'savefig.dpi': 450}


SCENARIOS = ['All', 'Straight', 'Curved', 'Intersection']


METHODS = ['Source', 'Zero-shot', 'Planning-only', 'OEL-AD']


TARGET_METHODS = ['Zero-shot', 'Planning-only', 'OEL-AD']


BAR_COLORS = {'Source': '#9782B2', 'Zero-shot': '#B7CADC', 'Planning-only': '#D5A474', 'OEL-AD': '#177F89'}


LINE_COLORS = {'Zero-shot': '#6C89A7', 'Planning-only': '#BC844B', 'OEL-AD': '#177F89'}


LINE_STYLES = {'Zero-shot': ('o', '-'), 'Planning-only': ('s', '--'), 'OEL-AD': ('D', '-.')}


L2 = {'Source': [0.6105471192790864, 0.5160859456195375, 0.5773313564624134, 0.6930574690544353],
 'Zero-shot': [0.8559140418130539, 0.8786085640209899, 0.7641622369151769, 0.8489639731879142],
 'Planning-only': [0.6942498465708467, 0.6861548364749304, 0.7588705483514652, 0.6918027970781581],
 'OEL-AD': [0.5740456225922282, 0.49392139988745115, 0.4840138577328772, 0.6625225777016828]}


L2_CI = {'Source': [0.02751362633513177, 0.04236166886258741, 0.051379357223359845, 0.029581649063610715],
 'Zero-shot': [0.05747624522820982, 0.10251685054044213, 0.24177722673044844, 0.05509007513276143],
 'Planning-only': [0.05889859895006644,
                   0.09696316789229076,
                   0.27403250252842243,
                   0.05600810030142411],
 'OEL-AD': [0.06091462418839366, 0.09631830548362658, 0.32603452621524975, 0.04810407564111219]}


COLLISION = {'Source': [0.06973144888344643, 0.06209088421628675, 0.18548315008491997, 0.05390858462374354],
 'Zero-shot': [0.4097639900109036, 0.38613081166272656, 2.077397910731244, 0.17418408507517416],
 'Planning-only': [0.41152263374485587,
                   0.5417651694247437,
                   1.0446343779677112,
                   0.19251925192519248],
 'OEL-AD': [0.1679504765924519, 0.10047281323877068, 0.6766381766381766, 0.15218188485515216]}


COLLISION_CI = {'Source': [0.027476314023121548, 0.036224225161617024, 0.20965142788228083, 0.028556834273179982],
 'Zero-shot': [0.3320998265415489, 0.37904026068250607, 3.230715704606745, 0.17073775102318736],
 'Planning-only': [0.26611043111589927,
                   0.4423736414706195,
                   1.7883913220242191,
                   0.24782796456948103],
 'OEL-AD': [0.11048392594272657, 0.08518784756516624, 1.0309743179009232, 0.16609298135415068]}


REGRET = {'Zero-shot': [0.575675560433881, 0.6406958636439166, 0.5676748624193865, 0.5163973662485619],
 'Planning-only': [0.44593706240976116,
                   0.4869328792060598,
                   0.5504082376725256,
                   0.39164639792509576],
 'OEL-AD': [0.3366704614007864, 0.30206106436267127, 0.28778332584150174, 0.3764320716612582]}


REGRET_CI = {'Zero-shot': [0.04662647056738667, 0.08628703973240592, 0.2032384157556908, 0.041999163398770856],
 'Planning-only': [0.05181392186238082,
                   0.09092585453677954,
                   0.23212798867400486,
                   0.03371142624200041],
 'OEL-AD': [0.03704300447210784, 0.06473710436924762, 0.18019124430949507, 0.03092220863235773]}


MODULE_NAMES = ['Visual encoder', 'Perception backbone', 'Shared agent feature', 'Motion head', 'Planning head']


GRADIENT_DATA = [{'module': 'Visual encoder',
  'mean_plan_grad_norm': 48.245851892697374,
  'mean_evo_grad_norm': 20.741277666965505,
  'mean_per_pair_shared_cosine': 0.09716810813885306},
 {'module': 'Perception backbone',
  'mean_plan_grad_norm': 32.8306314407471,
  'mean_evo_grad_norm': 19.763057871215903,
  'mean_per_pair_shared_cosine': 0.09782316133661098},
 {'module': 'Shared agent feature',
  'mean_plan_grad_norm': 10.070020019052345,
  'mean_evo_grad_norm': 0.3158556917755695,
  'mean_per_pair_shared_cosine': 0.013660287360478028},
 {'module': 'Motion head',
  'mean_plan_grad_norm': None,
  'mean_evo_grad_norm': 1.2498126880165983,
  'mean_per_pair_shared_cosine': None},
 {'module': 'Planning head',
  'mean_plan_grad_norm': 10.54356325270682,
  'mean_evo_grad_norm': None,
  'mean_per_pair_shared_cosine': None}]



# 2. Rendering helpers; everything required is defined in this file.
def configure_style():
    plt.rcParams.update(STYLE_RC)



def frame_axis(
    ax,
    title,
    ylabel,
    ylim,
    signed=False
):
    """
    Apply consistent journal-style formatting.

    - Black text
    - Black outer frame
    - Light gray grid
    - Black ticks
    """

    ax.set_title(
        title,
        loc="left",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        pad=18,
        color="black",
    )

    ax.set_ylabel(
        ylabel,
        fontsize=BODY_SIZE,
        labelpad=6,
        color="black",
    )

    ax.set_ylim(*ylim)

    x = np.arange(len(SCENARIOS))

    ax.set_xticks(x)
    ax.set_xticklabels(
        SCENARIOS,
        fontsize=TICK_SIZE,
        color="black",
    )

    # Tick styling
    ax.tick_params(
        axis="both",
        direction="out",
        length=3.4,
        width=TICK_WIDTH,
        colors="black",
        labelsize=TICK_SIZE,
    )

    # Subtle gray grid
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.8,
        color="#C6C6C6",
        zorder=0,
    )

    ax.set_axisbelow(True)

    # Pure black frame
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#000000")
        spine.set_linewidth(FRAME_WIDTH)

    # Separate "All" from specific road categories
    ax.axvline(
        0.5,
        color="#B8B8B8",
        linestyle="--",
        linewidth=0.9,
        zorder=1,
    )

    # Optional zero reference
    if signed:
        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.1,
            zorder=2,
        )

    ax.set_xlim(
        -0.55,
        len(SCENARIOS) - 0.45,
    )


def grouped_bars(ax, values, cis):
    """
    Four-method grouped bars.
    """

    x = np.arange(len(SCENARIOS))

    width = 0.185

    offsets = np.array([
        -1.5,
        -0.5,
         0.5,
         1.5,
    ]) * width

    for method, offset in zip(METHODS, offsets):

        ax.bar(
            x + offset,
            values[method],

            width=width,

            color=BAR_COLORS[method],
            edgecolor="black",
            linewidth=1.5,

            # Error bars
            yerr=cis[method],
            ecolor="black",
            capsize=2.2,

            error_kw={
                "elinewidth": 1.5,
                "capthick": 1.5,
            },

            zorder=3,
        )


def plot_regret(ax):

    x = np.arange(len(SCENARIOS))

    for method in TARGET_METHODS:

        marker, linestyle = LINE_STYLES[method]

        ax.errorbar(
            x,
            REGRET[method],

            yerr=REGRET_CI[method],

            # Line color
            color=LINE_COLORS[method],

            # Marker
            marker=marker,
            markersize=8.5,
            markeredgecolor="black",
            markeredgewidth=1.5,
            markerfacecolor=LINE_COLORS[method],

            # Line
            linewidth=2.8,
            linestyle=linestyle,

            # Black error bars
            ecolor="black",
            elinewidth=1.5,
            capsize=2.5,
            capthick=1.5,

            zorder=4,
        )


def draw_heatmaps(fig, summary, positions):
    """Draw both vector heatmaps into caller-supplied figure rectangles."""
    configure_style()
    module_names = MODULE_NAMES
    n_modules = len(module_names)
    palette = BAR_COLORS
    blue = palette['Zero-shot']
    teal = palette['OEL-AD']
    sand = palette['Planning-only']
    blue_dark = LINE_COLORS['Zero-shot']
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
        ax.tick_params(axis='both', direction='out', length=3.4, width=TICK_WIDTH,
                       colors='black', labelsize=TICK_SIZE)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(FRAME_WIDTH)
        ax.set_yticks(np.arange(.5, n_modules-.5, 1), minor=True)
        ax.grid(which='minor', axis='y', color='#C6C6C6', linestyle=':', linewidth=.65)
        ax.tick_params(which='minor', length=0)
    ax_norm.set_yticklabels(module_names, fontsize=BODY_SIZE)
    ax_norm.tick_params(axis='y', pad=2)
    for label in ax_norm.get_yticklabels():
        label.set_fontweight('normal')
        label.set_color('black')
    ax_cos.set_yticklabels([])
    ax_cos.tick_params(axis='y', length=0)
    ax_norm.set_xticks([0, 1])
    ax_norm.set_xticklabels(['L_plan', 'L_evo'], fontsize=BODY_SIZE)
    ax_cos.set_xticks([0])
    ax_cos.set_xticklabels(['Shared parameters'], fontsize=TICK_SIZE)
    for i, row in enumerate(summary):
        for j, key in enumerate(['mean_plan_grad_norm', 'mean_evo_grad_norm']):
            value = row[key]
            label = 'None' if value is None else format(value, '.3g')
            ax_norm.text(j, i, label, ha='center', va='center', fontsize=TICK_SIZE,
                         color='black', fontweight='normal')
        value = row['mean_per_pair_shared_cosine']
        ax_cos.text(0, i, 'N/A' if value is None else '%+.3f' % value,
                    ha='center', va='center', fontsize=TICK_SIZE, color='black',
                    fontweight='normal')
    cb = fig.colorbar(image_norm, cax=cax_norm)
    cb.set_ticks([.1, 1, 10, 100])
    cb.set_ticklabels(['0.1', '1', '10', '100'])
    cb.minorticks_off()
    cb.ax.tick_params(labelsize=TICK_SIZE, width=TICK_WIDTH, length=3.4)
    cc = fig.colorbar(image_cos, cax=cax_cos)
    cc.set_ticks([-1, -.5, 0, .5, 1])
    cc.set_ticklabels(['−1', '−0.5', '0', '0.5', '1'])
    cc.ax.tick_params(labelsize=TICK_SIZE, width=TICK_WIDTH, length=3.4)
    for bar in [cb, cc]:
        bar.outline.set_edgecolor('black')
        bar.outline.set_linewidth(FRAME_WIDTH)
    return SERIF, {'norm': ax_norm, 'cosine': ax_cos,
                            'norm_colorbar': cax_norm, 'cosine_colorbar': cax_cos}



# 3. Four-panel layout and uniform typography.
def build_figure():
    configure_style()
    summary = GRADIENT_DATA
    width, height = 24, 6
    fig = plt.figure(figsize=(width, height), facecolor='white')
    # One row of four panels, with room for the gradient module labels.
    bottom, panel_height = .25, .51
    axes_width = 3.80
    axes = [fig.add_axes([x/width, bottom, axes_width/width, panel_height])
            for x in (1.20, 6.15, 11.20)]
    frame_axis(axes[0], '(a) Planning L2', 'Avg. planning L2 (m)', (0, 1.17))
    grouped_bars(axes[0], L2, L2_CI)
    frame_axis(axes[1], '(b) Collision rate', 'Avg. collision rate (%)', (0, 6.0))
    grouped_bars(axes[1], COLLISION, COLLISION_CI)
    frame_axis(axes[2], '(c) Selection regret', 'Selection regret (m)', (0, .9))
    plot_regret(axes[2])
    handles = [Patch(facecolor=BAR_COLORS[m], edgecolor='black',
                     linewidth=.9, label=m) for m in METHODS]
    legend = fig.legend(handles=handles, loc='upper center', ncol=4,
               bbox_to_anchor=(.5, .99), bbox_transform=fig.transFigure,
               frameon=False, fontsize=BODY_SIZE,
               columnspacing=1.8, handletextpad=.6, handlelength=1.45)
    # Keep the heatmaps aligned with panels a-c; positions are in inches.
    def rectangle(x, w):
        return [x/width, bottom, w/width, panel_height]
    positions = {'norm': rectangle(18.10, 2.40),
                 'norm_colorbar': rectangle(20.63, .10),
                 'cosine': rectangle(21.60, 1.40),
                 'cosine_colorbar': rectangle(23.13, .10)}
    font, gradient_axes = draw_heatmaps(fig, summary, positions)
    gradient_title = fig.text(15.70/width, bottom+panel_height+18/(72*height),
             '(d) Gradient norms and shared cosine', ha='left', va='baseline',
             fontsize=TITLE_SIZE, fontweight='bold', color='black')
    # Apply the font consistently, then restore role-specific text sizes.
    titles = [ax._left_title for ax in axes] + [gradient_title]
    # Keep the existing scenario-axis limits.
    for ax in axes:
        ax.set_xlim(-.45, len(SCENARIOS)-.55)
    fig.canvas.draw()
    for text in fig.findobj(Text):
        text.set_fontfamily(font)
        text.set_fontsize(BODY_SIZE)
        text.set_fontweight('normal')
        text.set_color('black')
    for ax in fig.axes:
        ax.tick_params(axis='both', which='both', labelsize=TICK_SIZE)
    for ax in (gradient_axes['norm'], gradient_axes['cosine']):
        for text in ax.texts:
            text.set_fontsize(TICK_SIZE)
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right',
                 rotation_mode='anchor')
    gradient_axes['cosine'].set_xticklabels(['Shared\nparameters'],
                                             fontsize=TICK_SIZE)
    for title in titles:
        title.set_fontsize(TITLE_SIZE)
        title.set_fontweight('bold')
    fig.canvas.draw()
    return fig



# 4. Export to NEW files only.
def save_new_files(fig, output_dir):
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = 'fig_scenario_planning_gradient_flow_standalone'
    number = 0
    while True:
        stem = base if number == 0 else base + '_' + format(number, '03d')
        png_path = output_dir / (stem + '.png')
        pdf_path = output_dir / (stem + '.pdf')
        if png_path.exists() or pdf_path.exists():
            number += 1
            continue
        try:
            # Exclusive creation also prevents accidental concurrent overwrite.
            png_handle = png_path.open('xb')
        except FileExistsError:
            number += 1
            continue
        try:
            pdf_handle = pdf_path.open('xb')
        except FileExistsError:
            png_handle.close()
            png_path.unlink()  # Only the empty file created by this call.
            number += 1
            continue
        with png_handle, pdf_handle:
            fig.savefig(png_handle, format='png', dpi=450, facecolor='white',
                        bbox_inches='tight', pad_inches=.15)
            fig.savefig(pdf_handle, format='pdf', dpi=450, facecolor='white',
                        bbox_inches='tight', pad_inches=.15)
        return png_path, pdf_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent,
                        help='Output directory (default: beside this script).')
    args = parser.parse_args()
    fig = build_figure()
    png_path, pdf_path = save_new_files(fig, args.output_dir)
    plt.close(fig)
    print('PNG saved to:', png_path)
    print('PDF saved to:', pdf_path)


if __name__ == '__main__':
    main()
