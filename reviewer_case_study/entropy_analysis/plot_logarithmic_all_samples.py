#!/usr/bin/env python
"""Logarithmic least-squares fits y=a*ln(H)+b using ALL samples for BOTH metrics.
Collision high values are restored. Axis limits affect display only, not fitting.
Original data, previous scripts, statistics and figures are never modified.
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
CENTER=1.78


def fit_logarithmic(x,y):
    assert np.all(x>0), 'Entropy must be strictly positive for ln(H)'
    # Center the log predictor; response values (including collision zeros) are unchanged.
    z=np.log(x/CENTER)
    design=np.column_stack([z,np.ones_like(z)])
    coefficients,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    assert rank==2
    prediction=design@coefficients
    residual=y-prediction
    assert abs(float(residual.mean()))<1e-10
    assert np.allclose(design.T@residual,0,atol=1e-9)
    sse=float(np.dot(residual,residual))
    sst=float(np.dot(y-y.mean(),y-y.mean()))
    slope,at_reference=map(float,coefficients)
    return dict(n_fitted=len(y),x_reference=CENTER,coefficient_ln_H=slope,
        intercept=at_reference-slope*float(np.log(CENTER)),
        prediction_at_reference=at_reference,r_squared=1-sse/sst,
        rmse=float(np.sqrt(sse/len(y))),
        equation='y = coefficient_ln_H * ln(H) + intercept',
        centered_equation='y = coefficient_ln_H * ln(H/1.78) + prediction_at_reference',
        response_log_transformed=False)


def evaluate(fit,x):
    assert np.all(x>0)
    return fit['coefficient_ln_H']*np.log(x/fit['x_reference'])+fit['prediction_at_reference']


def main():
    folder=HERE/'figures'
    stem='entropy_vs_performance_logarithmic_all_samples_xlim_1p75_1p8_collision_ylim_0_1'
    for index in range(100000):
        name=stem if index==0 else stem+'_%03d'%index
        paths=[folder/(name+s) for s in ['.png','.pdf','_fit.csv','_coefficients.csv','_metadata.json']]
        if not any(p.exists() for p in paths):break
    else:raise RuntimeError('No unused output name')
    png,pdf,fitcsv,coefcsv,meta=paths
    protected=list(HERE.glob('*.py'))+list(HERE.glob('*.csv'))+list(folder.glob('*'))
    before={str(p):digest(p) for p in protected if p.is_file()}
    with SOURCE.open(newline='') as f:rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:(float(r['planning_entropy']),r['sample_token']))
    assert len(rows)==len({r['sample_token'] for r in rows})==3163
    x=np.array([float(r['planning_entropy']) for r in rows])
    l2=np.array([float(r['avg_planning_l2']) for r in rows])
    collision=np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([x,l2,collision])).all()
    visible=(x>=XMIN)&(x<=XMAX)
    # No entropy-range, response-value or residual filtering in either fit.
    fits=[fit_logarithmic(x,l2),fit_logarithmic(x,collision)]
    for fit,metric in zip(fits,['avg_planning_l2_m','avg_collision_pct']):
        fit.update(metric=metric,n_removed=0)
        assert fit['n_fitted']==len(rows)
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
    for j,(y,title,ylabel) in enumerate([
        (l2,'(a) Entropy vs. planning L2','Avg. planning L2 (m)'),
        (collision,'(b) Entropy vs. collision','Avg. collision (%)')]):
        ax=axes[j]
        points=ax.scatter(x,y,color='#507f80',s=3,marker='o',linewidths=0,
            alpha=.65,rasterized=False,zorder=3,label='Samples (all)')
        offsets=points.get_offsets()
        assert len(offsets)==len(rows)
        assert np.array_equal(offsets[:,0],x) and np.array_equal(offsets[:,1],y)
        line,=ax.plot(grid,curves[j],color='#b35436',linewidth=1.5,zorder=5,label='Logarithmic fit (OLS)')
        assert len(ax.lines)==1 and np.array_equal(line.get_ydata(),curves[j])
        ax.set(xlim=(XMIN,XMAX),ylim=(0,float(l2.max())*1.10 if j==0 else 1),
            xlabel='Planning entropy (nats)',ylabel=ylabel)
        ax.set_title(title,pad=8)
        ax.text(.04,.73,'R\u00b2 = %.4f'%fits[j]['r_squared'],transform=ax.transAxes,
            fontsize=8,va='top',color='black')
        ax.text(.04,.65,'Fit: all %s samples'%format(len(rows),','),transform=ax.transAxes,
            fontsize=8,va='top',color='black')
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
        writer.writerow(['planning_entropy','logarithmic_avg_planning_l2_m','logarithmic_avg_collision_pct'])
        writer.writerows(zip(grid,*curves))
    with coefcsv.open('x',newline='') as f:
        writer=csv.DictWriter(f,list(fits[0]));writer.writeheader();writer.writerows(fits)
    assert all(digest(Path(path))==sha for path,sha in before.items())
    from PIL import Image
    with Image.open(png) as im:
        assert im.size==(2864,1200) and all(abs(v-400)<.1 for v in im.info['dpi'])
    result=dict(source=str(SOURCE),source_sha256=digest(SOURCE),
        method='Logarithmic regression y=a*ln(H)+b fitted by ordinary least squares on untransformed responses; centered log-entropy predictor for numerical stability',
        all_samples_used_for_both_fits=True,n_samples=len(rows),n_scenes=len({r['scene_token'] for r in rows}),
        l2_samples_removed=0,collision_samples_removed=0,
        collision_samples_over_50_retained=int((collision>50).sum()),
        restored_collision_high_sample_tokens=[r['sample_token'] for r,c in zip(rows,collision) if c>50],
        n_points_per_scatter=len(rows),n_samples_inside_x_display=int(visible.sum()),
        n_samples_outside_x_display_but_used_for_fit=int((~visible).sum()),
        fits=fits,x_axis=[XMIN,XMAX],collision_y_axis_pct=[0,1],
        collision_nonzero_samples_above_y_display=int((visible&(collision>1)).sum()),
        fitted_grid_predictions_below_zero=[int((y<0).sum()) for y in curves],
        collision_fitted_grid_predictions_above_y_display=int((curves[1]>1).sum()),
        response_filter=False,response_log_transformed=False,entropy_log_base='natural',
        collision_zero_samples_retained=int((collision==0).sum()),
        nonnegative_constraint=False,robust_weights=False,
        winsorization=False,aggregation=False,fitted_values_clipped=False,
        fit_entropy_domain=[float(x.min()),float(x.max())],curve_display_domain=[float(grid.min()),float(grid.max())],
        interpretation='Illustrative all-sample logarithmic regressions; responses are not log-transformed, and zero collision observations remain included; axis limits clip drawing only. Fits use all 3163 frames, including all high collisions and 11 frames outside displayed entropy interval. This differs from the preceding illustrative linear plot, which fitted visible-entropy samples and removed >50% collision responses. R-squared is in-sample, not predictive validation; it must not be directly used as a same-cohort method comparison to that earlier plot.',
        previous_full_data_statistics_unchanged=True,font='Times New Roman',font_path=font,png_dpi=400,
        n_existing_files_verified_unchanged=len(before),png=str(png),pdf=str(pdf),
        fit_csv=str(fitcsv),coefficients_csv=str(coefcsv))
    with meta.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
