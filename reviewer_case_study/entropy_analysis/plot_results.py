"""Actual-data, Times New Roman two-panel IEEE cross-column figure."""
from common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt


def main():
    for path in (OUT/'fonts').glob('*.TTF'):fm.fontManager.addfont(str(path))
    font_path=fm.findfont(fm.FontProperties(family='Times New Roman'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':10,
            'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
            'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black',
            'xtick.color':'black','ytick.color':'black','axes.linewidth':.8,
            'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
            'mathtext.fontset':'custom','mathtext.rm':'Times New Roman',
            'mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})
    rows=list(csv.DictReader(open(OUT/'entropy_quantile_statistics.csv')))
    corr=next(csv.DictReader(open(OUT/'spearman_results.csv')))
    fig,axs=plt.subplots(1,2,figsize=(7.16,2.75))
    specifications=[('avg_planning_l2','l2_ci_low','l2_ci_high','Avg. planning L2 (m)',
                     '(a) Entropy vs. planning L2'),
                    ('avg_collision_pct','collision_pct_ci_low','collision_pct_ci_high','Avg. collision rate (%)',
                     '(b) Entropy vs. collision rate')]
    for ax,(key,low,high,label,title) in zip(axs,specifications):
        mean=np.array([float(r[key]) for r in rows])
        lower=np.array([float(r[low]) for r in rows]);upper=np.array([float(r[high]) for r in rows])
        assert (lower<=mean).all() and (upper>=mean).all()
        ax.bar(np.arange(5),mean,width=.61,color='#87aaa8',edgecolor='black',linewidth=.8,
               yerr=np.stack([mean-lower,upper-mean]),capsize=3,
               error_kw={'ecolor':'black','elinewidth':.85,'capthick':.85},zorder=3)
        ax.set_xticks(np.arange(5));ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5'])
        ax.set_xlabel('Entropy quantile');ax.set_ylabel(label)
        ax.set_title(title,pad=8)
        ax.set_ylim(0,float(upper.max())*(1.35 if key=='avg_planning_l2' else 1.18))
        ax.grid(axis='y',color='#d4d4d4',linestyle='--',linewidth=.6,zorder=0)
        ax.set_axisbelow(True);ax.tick_params(direction='out',length=3,width=.8)
    axs[0].text(.5,.94,r'$\rho_s = %.3f$'%float(corr['spearman_rho']),
                ha='center',va='top',transform=axs[0].transAxes,color='black',fontsize=10)
    fig.subplots_adjust(left=.085,right=.985,bottom=.20,top=.87,wspace=.34)
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'entropy_vs_performance.png',dpi=400,facecolor='white')
    fig.savefig(folder/'entropy_vs_performance.pdf',facecolor='white')
    write_json(OUT/'figure_metadata.json',dict(font_family='Times New Roman',font_file=record(font_path),
               width_inches=7.16,height_inches=2.75,png_dpi=400,png_pixels=[2864,1100],
               vector_pdf=True,source_table_sha256=digest(OUT/'entropy_quantile_statistics.csv'),
               confidence_intervals='95% scene-cluster percentile bootstrap; fixed observed quantile membership'))
    plt.close(fig)
    print('FIGURES SAVED',folder,flush=True)

if __name__=='__main__':main()
