#!/usr/bin/env python
"""Ordinary least-squares lines on the current response-trimmed scatter plots.
L2 retains every source row; only Collision >50 percent is excluded from panel b.
Regressions use the same visible-entropy samples as the preceding LOWESS plots.
No nonnegative constraint, clipping of fitted values, or robust weights in OLS.
Existing source code, measurements and prior outputs are never modified.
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
from matplotlib.ticker import FixedLocator,FormatStrFormatter,MaxNLocator
from plot_scatter_with_lowess_collision_ylim_0_1 import digest

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'per_sample_entropy.csv'
XMIN,XMAX=1.75,1.8
CUTOFF=50.


def fit_ols(x,y):
    x_reference=1.78
    design=np.column_stack([x-x_reference,np.ones_like(x)])
    coefficients,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    assert rank==2
    slope,at_reference=map(float,coefficients)
    prediction=design@coefficients
    residual=y-prediction
    assert abs(float(residual.mean()))<1e-10
    assert np.allclose(design.T@residual,0,atol=1e-9)
    sse=float(np.dot(residual,residual))
    sst=float(np.dot(y-y.mean(),y-y.mean()))
    return dict(n_fitted=len(y),slope=slope,intercept=at_reference-slope*x_reference,
        x_reference=x_reference,prediction_at_reference=at_reference,
        r_squared=1-sse/sst,rmse=float(np.sqrt(sse/len(y))),
        equation='y = slope * (H - 1.78) + prediction_at_reference')


def evaluate(fit,x):
    return fit['slope']*(x-fit['x_reference'])+fit['prediction_at_reference']


def main():
    folder=HERE/'figures'
    stem='entropy_vs_performance_linear_collision_le50_xlim_1p75_1p8_ylim_0_1'
    for index in range(100000):
        name=stem if index==0 else stem+'_%03d'%index
        paths=[folder/(name+s) for s in ['.png','.pdf','_fit.csv','_coefficients.csv','_metadata.json']]
        if not any(p.exists() for p in paths):break
    else:raise RuntimeError('No unused output names')
    png,pdf,fitcsv,coefcsv,meta=paths
    protected=list(HERE.glob('*.py'))+list(HERE.glob('*.csv'))+list(folder.glob('*'))
    before={str(p):digest(p) for p in protected if p.is_file()}
    with SOURCE.open(newline='') as f:rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:(float(r['planning_entropy']),r['sample_token']))
    assert len(rows)==len({r['sample_token'] for r in rows})
    x=np.array([float(r['planning_entropy']) for r in rows])
    l2=np.array([float(r['avg_planning_l2']) for r in rows])
    collision=np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([x,l2,collision])).all()
    visible=(x>=XMIN)&(x<=XMAX)
    keep_col=collision<=CUTOFF
    fit_col=visible&keep_col
    fits=[fit_ols(x[visible],l2[visible]),fit_ols(x[fit_col],collision[fit_col])]
    fits[0].update(metric='avg_planning_l2_m',n_removed_by_response=0,n_scatter_samples=len(rows))
    fits[1].update(metric='avg_collision_pct',n_removed_by_response=int((~keep_col).sum()),n_scatter_samples=int(keep_col.sum()))
    grid=np.linspace(x[visible].min(),x[visible].max(),600)
    curves=[evaluate(fit,grid) for fit in fits]
    assert all(np.isfinite(y).all() for y in curves)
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
    for j,(y,title,ylabel) in enumerate([
        (l2,'(a) Entropy vs. planning L2','Avg. planning L2 (m)'),
        (collision,'(b) Entropy vs. collision','Avg. collision (%)')]):
        ax=axes[j];selection=selections[j]
        points=ax.scatter(x[selection],y[selection],color='#507f80',s=3,marker='o',
            linewidths=0,alpha=.65,rasterized=False,zorder=3,label='Samples' if j==0 else 'Samples (filtered)')
        assert len(points.get_offsets())==int(selection.sum())
        if j==1:assert np.all(points.get_offsets()[:,1]<=CUTOFF)
        line,=ax.plot(grid,curves[j],color='#b35436',linewidth=1.5,zorder=5,label='Linear fit (OLS)')
        assert np.array_equal(line.get_ydata(),curves[j]) and len(ax.lines)==1
        ax.set(xlim=(XMIN,XMAX),ylim=(0,float(l2.max())*1.10 if j==0 else 1),
            xlabel='Planning entropy (nats)',ylabel=ylabel)
        ax.set_title(title,pad=8)
        ax.text(.04,.73,'R\u00b2 = %.4f'%fits[j]['r_squared'],transform=ax.transAxes,fontsize=8,va='top',color='black')
        if j==1:
            ax.text(.04,.65,'Collision >50%% excluded: %d'%int((~keep_col).sum()),
                transform=ax.transAxes,fontsize=8,va='top',color='black')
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
        writer.writerow(['planning_entropy','ols_avg_planning_l2_m','ols_filtered_avg_collision_pct'])
        writer.writerows(zip(grid,*curves))
    with coefcsv.open('x',newline='') as f:
        writer=csv.DictWriter(f,list(fits[0]));writer.writeheader();writer.writerows(fits)
    assert all(digest(Path(path))==sha for path,sha in before.items())
    from PIL import Image
    with Image.open(png) as im:
        assert im.size==(2864,1200) and all(abs(v-400)<.1 for v in im.info['dpi'])
    result=dict(source=str(SOURCE),source_sha256=digest(SOURCE),method='Ordinary least squares with intercept',
        fit_selection='Same observations as preceding LOWESS plot: fit only entropy in [1.75,1.80]; L2 has no response-based removal; Collision retains <=50 percent',
        l2_samples_all=len(rows),l2_samples_fitted=int(visible.sum()),
        collision_samples_retained=int(keep_col.sum()),collision_samples_removed=int((~keep_col).sum()),
        collision_samples_fitted=int(fit_col.sum()),fits=fits,
        x_axis=[XMIN,XMAX],collision_y_axis_pct=[0,1],
        nonnegative_constraint=False,robust_weights=False,fitted_values_clipped=False,
        line_domain=[float(grid.min()),float(grid.max())],
        fitted_grid_predictions_below_zero=[int((y<0).sum()) for y in curves],
        interpretation='Illustrative in-sample regressions; R-squared is not cross-validated performance. Frame dependence is not used for significance inference. Collision fit is conditional on the user-selected <=50% response filter. Full-data Spearman and prior analyses are unchanged.',
        font='Times New Roman',font_path=font,png_dpi=400,
        n_existing_files_verified_unchanged=len(before),
        png=str(png),pdf=str(pdf),fit_csv=str(fitcsv),coefficients_csv=str(coefcsv))
    with meta.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
