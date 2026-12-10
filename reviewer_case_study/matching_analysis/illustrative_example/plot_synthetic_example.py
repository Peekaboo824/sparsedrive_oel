"""Explicitly synthetic explanatory example, never experimental evidence.

Writes only to illustrative_example/. Original real analysis is read unchanged.
Synthetic counts are hand-chosen to illustrate one possible outcome; they are
not fitted to the checkpoint, an empirical prior, or desired paper results.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
ANALYSIS = OUT.parent
METHODS = ['Nearest Neighbor','Hungarian']
COLORS = ['#7D94A6','#5E9D92']
BINS = ['0–2 m','2–4 m','4–8 m','≥8 m']


def synthetic_tables():
    selected = np.array([1500,3500,7500,7500])
    evaluable = np.array([500,1500,4000,4000])
    correct = {'Nearest Neighbor':np.array([430,1395,3880,3960]),
               'Hungarian':np.array([450,1425,3920,3960])}
    matched = {'Nearest Neighbor':np.array([650,1750,4300,4300]),
               'Hungarian':np.array([600,1700,4250,4250])}
    summary,robustness = [],[]
    for method in METHODS:
        assert np.all(correct[method] <= evaluable)
        assert np.all(evaluable <= matched[method])
        assert np.all(matched[method] <= selected)
        count = int(matched[method].sum())
        targets = 10650 if method==METHODS[0] else count
        duplicates = 300 if method==METHODS[0] else 0
        summary.append(dict(data_kind='SYNTHETIC_NOT_EXPERIMENTAL',strategy=method,
            selected_count=int(selected.sum()),matched_count=count,
            evaluable_count=int(evaluable.sum()),correct_count=int(correct[method].sum()),
            unverifiable_count=count-int(evaluable.sum()),
            precision_pct=100*correct[method].sum()/evaluable.sum(),
            coverage_pct=100*count/selected.sum(),
            duplicate_detection_count=duplicates,unique_matched_detection_count=targets,
            duplicate_rate_pct=100*duplicates/targets,
            total_frames=2000,empty_frames=60,empty_match_rate_pct=3.))
        for j,label in enumerate(BINS):
            robustness.append(dict(data_kind='SYNTHETIC_NOT_EXPERIMENTAL',strategy=method,
                separation_bin=label,selected_count=int(selected[j]),
                matched_count=int(matched[method][j]),evaluable_count=int(evaluable[j]),
                correct_count=int(correct[method][j]),
                precision_pct=100*correct[method][j]/evaluable[j],
                coverage_pct=100*matched[method][j]/selected[j]))
    return pd.DataFrame(summary),pd.DataFrame(robustness)


def style():
    for font in (ANALYSIS.parent/'entropy_analysis/fonts').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':9,
        'text.color':'black','axes.labelcolor':'black','axes.edgecolor':'black',
        'xtick.color':'black','ytick.color':'black','axes.titlecolor':'black',
        'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})


def draw_pair(axes,summary,robustness,synthetic,letters=('a','b')):
    summary = summary.set_index('strategy')
    robustness = robustness.set_index(['strategy','separation_bin'])
    a,b = axes
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dedede',linewidth=.45)
        ax.tick_params(direction='out',length=3,width=.7,pad=2)
        ax.set_ylim(-4,108)
        ax.set_yticks([0,25,50,75,100])
        for spine in ax.spines.values():
            spine.set_color('black')
    for j,(method,color) in enumerate(zip(METHODS,COLORS)):
        row=summary.loc[method]
        x=np.arange(2)+(j-.5)*.31
        values=[row.precision_pct,row.coverage_pct]
        a.bar(x,values,width=.31,color=color,edgecolor='black',linewidth=.65,label=method)
        for pos,value in zip(x,values):
            if np.isfinite(value):
                a.text(pos,value+2,f'{value:.2f}',ha='center',va='bottom',fontsize=8)
        rr=robustness.loc[method].reindex(BINS)
        b.plot(np.arange(4),rr.precision_pct,color=color,marker=['o','s'][j],
            markersize=[5.8,3.8][j],linestyle=['-','--'][j],linewidth=1.35,
            markeredgecolor='black',markeredgewidth=.45)
    a.set_xticks([0,1])
    a.set_xticklabels(['Matching precision','Overall coverage'])
    a.set_ylabel('Rate (%)')
    a.set_title(f'({letters[0]}) '+('Synthetic quality example' if synthetic else 'Measured matching quality'),fontsize=10,pad=8)
    counts=[robustness.loc[m].reindex(BINS).evaluable_count.fillna(0).astype(int).to_numpy() for m in METHODS]
    b.set_xticks(np.arange(4))
    b.set_xticklabels([f'{label}\n({c}/{d})' for label,c,d in zip(BINS,*counts)],fontsize=8)
    b.set_xlim(-.3,3.3)
    b.set_ylabel('Matching precision (%)')
    b.set_xlabel('Agent separation; evaluable pairs (NN/H)',fontsize=8)
    b.set_title(f'({letters[1]}) '+('Synthetic density example' if synthetic else 'Measured density analysis'),fontsize=10,pad=8)
    if not synthetic:
        for j in range(4):
            if counts[0][j]==counts[1][j]==0:
                b.text(j,4,'N/A',ha='center',va='bottom',fontsize=8)
        b.text(.5,.62,'Only 9/5 evaluable pairs (NN/H)\nDensity trend remains undetermined',
            transform=b.transAxes,ha='center',fontsize=8)
    else:
        b.text(.5,.07,'Hand-chosen values; no measured confidence intervals',
            transform=b.transAxes,ha='center',fontsize=7.5)


def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'))
    fig.savefig(OUT/(name+'.png'),dpi=400)
    plt.close(fig)


def main():
    style()
    summary,robustness=synthetic_tables()
    summary.to_csv(OUT/'SYNTHETIC_quality_values.csv',index=False)
    robustness.to_csv(OUT/'SYNTHETIC_distance_values.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.15))
    fig.subplots_adjust(left=.075,right=.985,bottom=.23,top=.72,wspace=.31)
    draw_pair(axes,summary,robustness,True)
    fig.suptitle('SYNTHETIC ILLUSTRATION — NOT EXPERIMENTAL RESULTS',
        x=.5,y=.985,fontsize=10,fontweight='bold')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,.92),fontsize=9)
    fig.text(.5,.012,'Illustrative values only; not evidence, estimates, or targets for OEL-AD.',ha='center',fontsize=8)
    save(fig,'SYNTHETIC_matching_quality_robustness')

    measured=pd.read_csv(ANALYSIS/'matching_quality_summary.csv')
    measured_robustness=pd.read_csv(ANALYSIS/'matching_robustness_by_distance.csv')
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.95))
    fig.subplots_adjust(left=.075,right=.985,bottom=.13,top=.83,wspace=.31,hspace=.65)
    draw_pair(axes[0],measured,measured_robustness,False,('a','b'))
    draw_pair(axes[1],summary,robustness,True,('c','d'))
    fig.suptitle('MEASURED AUDIT vs. SYNTHETIC ILLUSTRATION',y=.985,fontsize=11,fontweight='bold')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,.955),fontsize=9)
    fig.text(.5,.015,'Top row: real frozen-checkpoint audit. Bottom row: invented examples, NOT experimental evidence.\nAll panels share a 0–100% tick scale; point estimates only.',ha='center',fontsize=8)
    save(fig,'MEASURED_vs_SYNTHETIC_comparison')
    (OUT/'EXAMPLE_NOTES.txt').write_text('''本子目录仅用于解释图形和指标，不包含新增模型实验。
SYNTHETIC_* CSV 和图中的数值均为手工设定的模拟数据，不能写成论文实验结果。
示例 NN precision=9665/10000=96.65%，Hungarian=9755/10000=97.55%；
coverage 分别为11000/20000=55%和10800/20000=54%。
分组正确数与总体 precision 严格加权一致；每组均有足量模拟身份样本。
近距离 precision 较低、Hungarian 略高，只是演示一种可能情形，没有预设真实趋势。
不存在通用的“应该达到”的 precision 或 coverage 门槛。
合理证据应有充分、独立的身份可验证样本，同时报告覆盖、未知身份和重复关联。
Hungarian 只能保证一对一，不能保证提升身份 precision；覆盖可能下降。
模型行为和候选完全相同时，两种带可拒绝分配方法的 empty-match 集合应相同；示例均设为3%。
没有伪造 bootstrap 或置信区间。计时和 matchable coverage 未模拟。
MEASURED_vs_SYNTHETIC_comparison 上排来自原始真实 CSV，下排为模拟数值；统一百分比刻度便于比较。
原真实结果、论文图、统计数据及其校验清单均未修改。
复现：使用 sparsedrive 环境运行本目录 plot_synthetic_example.py。
''')
    (OUT/'SYNTHETIC_metadata.json').write_text(json.dumps(dict(
        data_kind='SYNTHETIC_NOT_EXPERIMENTAL',source='Hand-chosen explanatory counts',
        empirical_calibration=False,measured_confidence_intervals=False,
        allowed_use='Explanatory layout and metric comparison only',
        original_measured_files_modified=False),indent=2))
    print(summary[['strategy','precision_pct','coverage_pct','duplicate_rate_pct']].to_string(index=False))
    print('Saved labeled synthetic example and measured-vs-synthetic comparison:',OUT)


if __name__=='__main__':
    main()
