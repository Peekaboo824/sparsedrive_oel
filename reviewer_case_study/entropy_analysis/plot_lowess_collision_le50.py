#!/usr/bin/env python
"""Supplementary response-trimmed Collision plot; L2 is completely unchanged.
User-selected cutoff: keep per-sample Avg. Collision <=50 percent for panel b.
Original data, original analyses, figures, code and weights remain read only.
"""
import csv
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator
from plot_scatter_with_lowess_collision_ylim_0_1 import digest, local_linear_lowess

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'per_sample_entropy.csv'
REFERENCE=HERE/'figures/entropy_vs_performance_scatter_lowess_xlim_1p75_1p8_collision_ylim_0_1_fit.csv'
XMIN,XMAX=1.75,1.8
CUTOFF_PCT=50.
FRAC=.35


def main():
    folder=HERE/'figures'
    stem='entropy_vs_performance_lowess_collision_le50_xlim_1p75_1p8_ylim_0_1'
    for index in range(100000):
        name=stem if index==0 else stem+'_%03d'%index
        paths=[folder/(name+s) for s in ['.png','.pdf','_fit.csv','_excluded_collision.csv','_metadata.json']]
        if not any(p.exists() for p in paths):break
    else:raise RuntimeError('No unused output name')
    png,pdf,fitcsv,excludedcsv,meta=paths
    protected=list(HERE.glob('*.py'))+list(HERE.glob('*.csv'))+list(folder.glob('*'))
    before={str(p):digest(p) for p in protected if p.is_file()}
    with SOURCE.open(newline='') as f:rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:(float(r['planning_entropy']),r['sample_token']))
    assert len(rows)==len({r['sample_token'] for r in rows})
    x=np.array([float(r['planning_entropy']) for r in rows])
    l2=np.array([float(r['avg_planning_l2']) for r in rows])
    col=np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([x,l2,col])).all()
    visible=(x>=XMIN)&(x<=XMAX)
    keep_col=col<=CUTOFF_PCT
    fit_col=visible&keep_col
    excluded=[r for r,keep in zip(rows,keep_col) if not keep]
    grid=np.linspace(x[visible].min(),x[visible].max(),600)
    assert grid.min()>=x[fit_col].min() and grid.max()<=x[fit_col].max()
    fl2,l2_info=local_linear_lowess(x[visible],l2[visible],grid,frac=FRAC)
    fcol,col_info=local_linear_lowess(x[fit_col],col[fit_col],grid,frac=FRAC)
    # Verify full L2 data and curve agree with the prior unfiltered analysis.
    with REFERENCE.open(newline='') as f:oldfit=list(csv.DictReader(f))
    assert np.array_equal(grid,np.array([float(r['planning_entropy']) for r in oldfit]))
    assert np.array_equal(fl2,np.array([float(r['lowess_avg_planning_l2_m']) for r in oldfit]))
    for p in (HERE/'fonts').glob('*.TTF'):fm.fontManager.addfont(str(p))
    font=fm.findfont(fm.FontProperties(family='Times New Roman'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,
        'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black',
        'xtick.color':'black','ytick.color':'black','axes.linewidth':.8,
        'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,
        'ps.fonttype':42,'path.simplify':False,'agg.path.chunksize':0})
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.0))
    selections=[np.ones(len(rows),dtype=bool),keep_col]
    for j,(y,fit,ylabel,title) in enumerate([
        (l2,fl2,'Avg. planning L2 (m)','(a) Entropy vs. planning L2'),
        (col,fcol,'Avg. collision (%)','(b) Entropy vs. collision')]):
        ax=axes[j];selection=selections[j]
        points=ax.scatter(x[selection],y[selection],color='#507f80',s=3,marker='o',
            linewidths=0,alpha=.65,rasterized=False,zorder=3,label='Samples' if j==0 else 'Samples (filtered)')
        assert len(points.get_offsets())==int(selection.sum())
        if j==1:assert np.all(points.get_offsets()[:,1]<=CUTOFF_PCT)
        line,=ax.plot(grid,fit,color='#b35436',linewidth=1.5,zorder=5,label='LOWESS fit')
        assert len(ax.lines)==1 and np.array_equal(line.get_ydata(),fit)
        ax.set(xlim=(XMIN,XMAX),ylim=(0,float(l2.max())*1.10 if j==0 else 1),
            xlabel='Planning entropy (nats)',ylabel=ylabel)
        if j==1:
            ax.text(.04,.72,'Collision >50%% excluded: %d'%len(excluded),transform=ax.transAxes,
                fontsize=8,color='black',va='top')
        ax.set_title(title,pad=8)
        ax.xaxis.set_major_locator(FixedLocator([1.75,1.76,1.77,1.78,1.79,1.80]))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(direction='out',length=3,width=.8)
        ax.grid(axis='both',color='#d4d4d4',linestyle='--',linewidth=.6)
        ax.set_axisbelow(True)
        ax.legend(loc='upper left',frameon=False,fontsize=8,handlelength=1.8)
    fig.subplots_adjust(left=.085,right=.96,bottom=.22,top=.87,wspace=.34)
    fig.savefig(png,dpi=400,facecolor='white')
    fig.savefig(pdf,facecolor='white')
    plt.close(fig)
    with fitcsv.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['planning_entropy','unchanged_lowess_avg_planning_l2_m','filtered_lowess_avg_collision_pct'])
        writer.writerows(zip(grid,fl2,fcol))
    with excludedcsv.open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0])+['excluded_from','exclusion_rule'])
        writer.writeheader()
        writer.writerows(dict(r,excluded_from='Collision panel and Collision fit only; L2 retained',
            exclusion_rule='avg_collision_pct >50') for r in excluded)
    assert all(digest(Path(path))==value for path,value in before.items())
    result=dict(source=str(SOURCE),source_sha256=digest(SOURCE),supplementary_filtered_analysis=True,
        collision_filter=dict(user_selected=True,rule='Exclude avg_collision_pct >50; retain <=50',
            units='percent',n_removed=int((~keep_col).sum()),n_retained=int(keep_col.sum()),
            n_removed_within_x_axis=int((visible&~keep_col).sum()),
            n_retained_within_x_axis=int(fit_col.sum())),
        l2=dict(n_removed=0,n_samples=len(rows),n_fitted_samples=int(visible.sum()),
            original_curve_bit_identical=True,reference_curve_file=str(REFERENCE),
            reference_curve_file_sha256=digest(REFERENCE)),
        collision_curve_peak_pct=float(fcol.max()),collision_curve_peak_entropy=float(grid[fcol.argmax()]),
        remaining_collision_points_above_y_axis=int((fit_col&(col>1)).sum()),
        collision_curve_grid_points_above_y_axis=int((fcol>1).sum()),
        fitting_method='Nonnegative local-linear LOWESS-style WLS, tricube nearest-neighbor weights',
        frac=FRAC,robust_iterations=0,l2_fit=l2_info,collision_fit=col_info,
        x_axis=[XMIN,XMAX],collision_y_axis_pct=[0,1],font='Times New Roman',font_path=font,
        png_dpi=400,n_existing_files_verified_unchanged=len(before),
        interpretation='Response-trimmed supplementary descriptive analysis, conditional on Collision <=50%. It does not replace full-data results or establish a stronger entropy-performance association. No changes to original dataset, Spearman results, quintile tables or original figures.',
        png=str(png),pdf=str(pdf),fit_csv=str(fitcsv),excluded_samples_csv=str(excludedcsv))
    with meta.open('x') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
