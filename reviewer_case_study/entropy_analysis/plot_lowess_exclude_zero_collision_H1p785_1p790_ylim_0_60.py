#!/usr/bin/env python
"""Supplementary LOWESS: exclude zero Collision only when 1.785 <= H <= 1.790.
All original scatter points remain displayed; exclusion affects panel b fitting only. All nonzero Collision values, including high values, remain in the fit.
Fits use only observations in the requested display range [1.75, 1.80].
Existing files are read only. Outputs have fresh names on every run.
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
FRAC = .35
XMIN, XMAX = 1.75, 1.8


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def local_linear_lowess(x,y,grid,frac=FRAC):
    """Tricube k-nearest-neighbor local linear WLS, no robust iterations.

    Fit y ~= intercept + slope * ((x-target)/bandwidth). The intercept is
    constrained >=0 because both response metrics are nonnegative. Where the
    unconstrained intercept is negative, the exact constrained WLS optimum has
    intercept=0 and slope=sum(w*t*y)/sum(w*t*t). No data or residual is removed.
    """
    k=max(3,int(np.ceil(frac*len(x))))
    fitted=[]
    active=0
    for target in grid:
        distance=np.abs(x-target)
        bandwidth=float(np.partition(distance,k-1)[k-1])
        assert bandwidth>0
        t=(x-target)/bandwidth
        w=np.maximum(1-np.minimum(np.abs(t),1)**3,0)**3
        s0=w.sum();s1=np.dot(w,t);s2=np.dot(w,t*t)
        t0=np.dot(w,y);t1=np.dot(w,t*y)
        determinant=s0*s2-s1*s1
        assert determinant>1e-12 and s0>0
        intercept=(s2*t0-s1*t1)/determinant
        if intercept<0:
            intercept=0.
            active+=1
        fitted.append(intercept)
    fitted=np.asarray(fitted)
    assert np.isfinite(fitted).all() and (fitted>=0).all()
    return fitted,dict(frac=frac,n_neighbors=k,nonnegative_constraint_active_grid_points=active)


def main():
    folder=HERE/'figures'
    stem='entropy_vs_performance_lowess_exclude_zero_H1p785_1p790_collision_ylim_0_60'
    for index in range(100000):
        name=stem if index==0 else stem+'_%03d'%index
        paths=[folder/(name+s) for s in ['.png','.pdf','_fit.csv','_metadata.json','_excluded_from_collision_fit.csv']]
        if not any(p.exists() for p in paths):break
    else:raise RuntimeError('No unused output name')
    png,pdf,fitcsv,meta,excludedcsv=paths
    protected=list(HERE.glob('*.py'))+list(HERE.glob('*.csv'))+list(folder.glob('*'))
    before={str(p):digest(p) for p in protected if p.is_file()}
    with SOURCE.open(newline='') as f:
        rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:(float(r['planning_entropy']),r['sample_token']))
    assert len(rows)==len({r['sample_token'] for r in rows})
    x=np.array([float(r['planning_entropy']) for r in rows])
    l2=np.array([float(r['avg_planning_l2']) for r in rows])
    col=np.array([float(r['avg_collision_pct']) for r in rows])
    assert np.isfinite(np.stack([x,l2,col])).all()
    mask=(x>=XMIN)&(x<=XMAX)
    exclude_zero=(x>=1.785)&(x<=1.790)&(col==0)
    collision_fit_mask=mask&~exclude_zero
    assert not np.any(exclude_zero&(col>0))
    assert int((collision_fit_mask&(col>0)).sum())==int((mask&(col>0)).sum())
    grid=np.linspace(x[mask].min(),x[mask].max(),600)
    fl2,l2_info=local_linear_lowess(x[mask],l2[mask],grid)
    fcol,col_info=local_linear_lowess(x[collision_fit_mask],col[collision_fit_mask],grid)
    # Verify the same local-linear calculation exactly reproduces a constant
    # measured response on these actual entropy locations (including ties).
    constant=np.full(mask.sum(),float(l2[mask].mean()))
    constant_fit,_=local_linear_lowess(x[mask],constant,grid)
    assert np.allclose(constant_fit,constant[0],rtol=1e-10,atol=1e-10)
    for p in (HERE/'fonts').glob('*.TTF'):fm.fontManager.addfont(str(p))
    font=fm.findfont(fm.FontProperties(family='Times New Roman'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,
        'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black',
        'xtick.color':'black','ytick.color':'black','axes.linewidth':.8,
        'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,
        'ps.fonttype':42,'path.simplify':False,'agg.path.chunksize':0})
    fig,axes=plt.subplots(1,2,figsize=(7.16,3.0))
    for ax,y,fit,ylabel,title in [
        (axes[0],l2,fl2,'Avg. planning L2 (m)','(a) Entropy vs. planning L2'),
        (axes[1],col,fcol,'Avg. collision (%)','(b) Entropy vs. collision')]:
        points=ax.scatter(x,y,color='#507f80',s=3,marker='o',linewidths=0,
                          alpha=.65,rasterized=False,zorder=3,label='Samples (all)')
        assert len(points.get_offsets())==len(rows)
        line,=ax.plot(grid,fit,color='#b35436',linewidth=1.5,zorder=5,label='LOWESS fit' if ax is axes[0] else 'LOWESS (selected)')
        assert np.array_equal(line.get_xdata(),grid) and np.array_equal(line.get_ydata(),fit)
        assert len(ax.lines)==1
        ax.set(xlim=(XMIN,XMAX),ylim=(0,float(y.max())*1.10),
               xlabel='Planning entropy (nats)',ylabel=ylabel)
        if ax is axes[1]:
            ax.set_ylim(0,60)
            assert tuple(ax.get_ylim()) == (0.0,60.0)
            ax.text(.04,.72,'Fit excludes collision=0\nfor 1.785 <= H <= 1.790\n(n=%d)'%int(exclude_zero.sum()),
                transform=ax.transAxes,fontsize=7.5,color='black',va='top')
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
        writer.writerow(['planning_entropy','lowess_avg_planning_l2_m','lowess_avg_collision_pct'])
        writer.writerows(zip(grid,fl2,fcol))
    reference_fit=folder/'entropy_vs_performance_scatter_lowess_xlim_1p75_1p8_fit.csv'
    with reference_fit.open(newline='') as f:original_fit=list(csv.DictReader(f))
    assert np.array_equal(fl2,np.array([float(r['lowess_avg_planning_l2_m']) for r in original_fit])), 'L2 curve must remain unchanged'
    with excludedcsv.open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0])+['exclusion_rule','excluded_from'])
        writer.writeheader()
        writer.writerows(dict(r,exclusion_rule='1.785 <= planning_entropy <= 1.790 AND avg_collision_pct == 0',
            excluded_from='Collision LOWESS fitting only; original scatter point and L2 retained')
            for r,excluded in zip(rows,exclude_zero) if excluded)
    previous_selected_fit=folder/'entropy_vs_performance_lowess_exclude_zero_H1p785_1p790_fullcurve_fit.csv'
    assert digest(fitcsv)==digest(previous_selected_fit), 'Only axis display may change'
    assert all(digest(Path(path))==value for path,value in before.items())
    result=dict(source=str(SOURCE),source_sha256=digest(SOURCE),n_samples=len(rows),
        n_l2_fitted_samples=int(mask.sum()),n_collision_fitted_samples=int(collision_fit_mask.sum()),
        n_displayed_samples=int(mask.sum()),
        collision_fit_exclusion=dict(rule='1.785 <= H <= 1.790 AND Collision == 0',
            entropy_bounds_inclusive=True,n_excluded=int(exclude_zero.sum()),
            n_retained_all_domain=int((~exclude_zero).sum()),
            all_nonzero_samples_retained=True,collision_gt50_retained=int((collision_fit_mask&(col>50)).sum())),
        original_scatter_points_preserved=True,
        collision_curve_peak_pct=float(fcol.max()),collision_curve_peak_entropy=float(grid[fcol.argmax()]),
        collision_y_axis_range_pct=[0,60],
        collision_points_above_y_display=int((mask&(col>60)).sum()),
        collision_fit_grid_points_above_y_display=int((fcol>60).sum()),
        l2_fit_values_bit_identical=True,collision_refitted=True,
        selected_fit_values_bit_identical_to_requested_figure=True,
        requested_figure_fit_csv=str(previous_selected_fit),
        original_fit_csv=str(reference_fit),original_fit_csv_sha256=digest(reference_fit),
        x_axis_range=[XMIN,XMAX],curve_domain=[float(grid.min()),float(grid.max())],
        fit_method='LOWESS-style local-linear weighted least squares with tricube distance weights and nonnegative intercept constraint',
        frac=FRAC,robust_iterations=0,
        rationale='No robust residual downweighting: sparse high collisions contribute to estimated local conditional mean. Nonnegative intercept is a priori response-domain constraint for both metrics.',
        bandwidth_selection='Fixed frac=0.35 for both panels, chosen before inspecting curves; no tuning to force an increasing trend',
        lowess_l2=l2_info,lowess_collision=col_info,
        sample_aggregation=False,sensitivity_analysis_only=True,selective_zero_response_exclusion=True,jitter=False,extrapolation=False,
        interpretation='Selected-data sensitivity analysis: zero responses are excluded only in the user-specified entropy interval. This outcome- and entropy-dependent selection alters the estimand and may raise the local curve mechanically. It is not an unbiased whole-cohort collision trend or evidence of stronger population association. All scatter points, source data, full-cohort means, Spearman statistics and prior figures remain unchanged. No confidence band is claimed.',
        constant_response_reproduction_verified=True,
        font='Times New Roman',font_path=font,png_dpi=400,
        scatter_points_per_panel=len(rows),curves_per_panel=1,
        png=str(png),pdf=str(pdf),fitted_values_csv=str(fitcsv),excluded_from_collision_fit_csv=str(excludedcsv),
        n_existing_files_verified_unchanged=len(before))
    with meta.open('x') as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
