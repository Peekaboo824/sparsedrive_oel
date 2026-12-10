"""Paper-sized, truthful matching quality/robustness figure from measured CSVs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
METHODS = ['Nearest Neighbor', 'Hungarian']
BINS = ['0–2 m', '2–4 m', '4–8 m', '≥8 m']
COLORS = ['#7D94A6', '#5E9D92']


def main():
    fonts = next(p for p in OUT.parents if (p/'projects/mmdet3d_plugin').is_dir()) / 'reviewer_case_study/entropy_analysis/fonts'
    for font in fonts.glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    font_path = font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman', 'font.size':9,
        'text.color':'black', 'axes.labelcolor':'black', 'axes.edgecolor':'black',
        'xtick.color':'black', 'ytick.color':'black', 'axes.titlecolor':'black',
        'axes.linewidth':.7, 'pdf.fonttype':42, 'ps.fonttype':42,
        'figure.facecolor':'white', 'axes.facecolor':'white',
        'savefig.facecolor':'white', 'mathtext.fontset':'stix'})
    summary = pd.read_csv(OUT / 'matching_quality_summary.csv').set_index('strategy')
    robustness = pd.read_csv(OUT / 'matching_robustness_by_distance.csv').set_index(['strategy','separation_bin'])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.20, 3.05))
    fig.subplots_adjust(left=.075, right=.99, bottom=.24, top=.78, wspace=.32)
    for panel in [ax,bx]:
        panel.set_axisbelow(True)
        panel.grid(axis='y', color='#dedede', linewidth=.45)
        panel.tick_params(direction='out', length=3, width=.7, pad=2)
        for spine in panel.spines.values():
            spine.set_color('black')
    x = np.arange(2)
    width = .31
    ymax = 112.
    for k, (method, color) in enumerate(zip(METHODS,COLORS)):
        row = summary.loc[method]
        values = [row.precision_pct, row.coverage_pct]
        positions = x + (k - .5) * width
        ax.bar(positions, values, width=width, color=color, edgecolor='black', linewidth=.65, label=method)
        for j, (px, value) in enumerate(zip(positions,values)):
            if np.isfinite(value):
                upper = row.get(['precision','coverage'][j]+'_ci_high_pct',np.nan)
                label_height = max(value,upper) if np.isfinite(upper) else value
                ax.text(px, label_height + ymax*.025, f'{value:.2f}', ha='center', va='bottom', fontsize=8)
            else:
                ax.text(px, 3, 'N/A', ha='center', va='bottom', fontsize=8)
        for j, metric in enumerate(['precision','coverage']):
            # Sparse scene bootstrap can give misleadingly narrow intervals.
            if metric == 'precision' and not row.precision_ci_supported_by_10_scenes:
                continue
            low, high = row.get(metric+'_ci_low_pct',np.nan), row.get(metric+'_ci_high_pct',np.nan)
            if np.isfinite(values[j]) and np.isfinite(low) and np.isfinite(high):
                ax.errorbar(positions[j], values[j], yerr=[[max(0,values[j]-low)],[max(0,high-values[j])]],
                    fmt='none', ecolor='black', elinewidth=.7, capsize=2, capthick=.7)
    ax.set_xticks(x)
    ax.set_xticklabels(['Matching precision','Overall coverage'])
    ax.set_ylabel('Rate (%)')
    ax.set_ylim(0,ymax)
    ax.set_yticks([0,25,50,75,100])
    ax.set_title('(a) Matching quality comparison', fontsize=10, pad=9)

    numbers = []
    for method, color, marker, style, size in zip(METHODS, COLORS, ['o','s'],['-','--'],[6,3.5]):
        rows = robustness.loc[method].reindex(BINS)
        values = rows.precision_pct.to_numpy()
        bx.plot(np.arange(4), values, color=color, marker=marker, markersize=size,
            linewidth=1.35, linestyle=style, markeredgecolor='black', markeredgewidth=.45, label=method)
        for j, (_, row) in enumerate(rows.iterrows()):
            if row.precision_ci_supported_by_10_scenes and np.isfinite(row.precision_ci_low_pct):
                bx.errorbar(j, row.precision_pct, yerr=[[max(0,row.precision_pct-row.precision_ci_low_pct)],
                    [max(0,row.precision_ci_high_pct-row.precision_pct)]], fmt='none',
                    ecolor=color, elinewidth=.9, capsize=2)
        numbers.append(rows.evaluable_count.fillna(0).astype(int).to_numpy())
    for j in range(4):
        if numbers[0][j] == numbers[1][j] == 0:
            bx.text(j, 3, 'N/A', ha='center', fontsize=8, color='black')
    bx.set_xticks(np.arange(4))
    bx.set_xticklabels([f'{label}\n({a}/{b})' for label,a,b in zip(BINS,*numbers)],fontsize=8)
    bx.set_xlabel('Agent separation; evaluable pairs (NN/H)', labelpad=3)
    bx.set_ylabel('Matching precision (%)')
    finite_precision=[]
    for method in METHODS:
        rr=robustness.loc[method].reindex(BINS)
        finite_precision.extend(rr[['precision_pct','precision_ci_low_pct']].to_numpy().ravel())
    finite_precision=np.asarray(finite_precision)
    finite_precision=finite_precision[np.isfinite(finite_precision)]
    ylow=max(0.,5*np.floor(finite_precision.min()/5)) if len(finite_precision) else 0.
    bx.set_ylim(ylow,102)
    bx.set_xlim(-.3,3.3)
    bx.set_yticks(np.arange(ylow,101,1 if ylow>=95 else 2 if ylow>=90 else 5 if ylow>=70 else 25))
    bx.set_title('(b) Matching robustness', fontsize=10, pad=9)
    if summary.evaluable_scenes.max() < 10:
        nn_n, hu_n = (int(summary.loc[m].evaluable_count) for m in METHODS)
        bx.text(.5,.65,f'Sparse identity validation: {nn_n}/{hu_n} pairs (NN/H)\nInsufficient evidence for a density trend',
            transform=bx.transAxes,ha='center',va='center',fontsize=8,color='black')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
        bbox_to_anchor=(.5,.94), handlelength=1.7, columnspacing=2.4, fontsize=9)
    fig.suptitle('Stage2 v2 — native geometry-matching replay', fontsize=10, y=.99)
    fig.text(.5,.015,'Boston custom split; recorded Stage2 training overlap: 0/3727',ha='center',fontsize=7.5,color='black')
    fig.savefig(OUT / 'figures/matching_quality_robustness.pdf')
    fig.savefig(OUT / 'figures/matching_quality_robustness.png', dpi=400)
    plt.close(fig)
    (OUT / 'figure_metadata.json').write_text(json.dumps(dict(font=font_path,
        width_inches=7.2, height_inches=3.05, png_dpi=400,
        robustness_axis_min_pct=float(ylow),robustness_axis_max_pct=102,
        precision_denominator='reliably identity-evaluable output pairs',
        coverage_denominator='all Top10 selected queries in triggered real-next frames',
        ci_rule='Scene-cluster percentile intervals shown for precision only if >=10 contributing scenes; sparse/unknown bins are N/A, not zero',
        cohort='94-scene Boston custom evaluation; 0 samples overlap recorded Stage2-v2 training annotations'), indent=2))


if __name__ == '__main__':
    main()
