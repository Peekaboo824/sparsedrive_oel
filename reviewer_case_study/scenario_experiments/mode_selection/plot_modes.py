#!/usr/bin/env python
"""Figures for saved candidate quality, score ordering and mode-index diagnostics."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_modes import OUT,METHODS,CATEGORIES,readcsv
NAMES=['Zero-shot','Planning-only','OEL-AD']
COLORS=['#7a8290','#df9344','#258a85']
FIG=OUT/'figures'


def save(fig,name,bottom=0.):
    fig.tight_layout(rect=(0,bottom,1,.94))
    for suffix in ['pdf','png']:fig.savefig(FIG/(name+'.'+suffix),dpi=180)
    plt.close(fig)


def grouped(ax,index,key,title,ylabel,ci=False):
    x=np.arange(4);w=.25
    for mi,(m,name,col) in enumerate(zip(METHODS,NAMES,COLORS)):
        vals=np.array([float(index[(cat,m)][key]) for cat in CATEGORIES])
        kwargs={}
        if ci:
            lo=np.array([float(index[(cat,m)][key+'_ci_low']) for cat in CATEGORIES])
            hi=np.array([float(index[(cat,m)][key+'_ci_high']) for cat in CATEGORIES])
            kwargs={'yerr':np.stack([np.maximum(0,vals-lo),np.maximum(0,hi-vals)]),'capsize':2}
        ax.bar(x+(mi-1)*w,vals,w,label=name,color=col,**kwargs)
    ax.set_xticks(x,CATEGORIES)
    ax.set(title=title,ylabel=ylabel)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)


def main():
    FIG.mkdir(exist_ok=True)
    metrics=readcsv(OUT/'mode_metrics_by_scenario.csv')
    index={(r['scenario'],r['method']):r for r in metrics}
    fig,axs=plt.subplots(1,3,figsize=(16,4.5))
    for ax,key,title in zip(axs,['selected_Avg_L2_m','oracle_Avg_L2_m','selection_regret_m'],['Actual selected trajectory','Oracle among 6 candidates','Selection regret = selected - oracle']):
        grouped(ax,index,key,title,'Avg planning L2 (m)',ci=True)
    axs[0].legend(fontsize=8)
    fig.suptitle('Saved-output planning diagnostics | Same 3,159 GT-valid frames; scene bootstrap 95% CI',fontsize=11)
    save(fig,'candidate_quality_and_regret')
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    grouped(axs[0],index,'oracle_hit_pct','Selected candidate is the GT-best candidate','Oracle hit rate (%)',ci=True)
    grouped(axs[1],index,'pairwise_score_order_accuracy_pct','Does a higher saved score rank a better candidate?','Pairwise score-order accuracy (%)')
    axs[1].axhline(50,c='black',ls='--',lw=1,label='Chance / tied scores')
    handles,labels=axs[1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=9)
    fig.suptitle('Mode selection quality | Scores include collision rescoring; not raw-head logits',fontsize=11)
    save(fig,'mode_selection_quality',bottom=.12)
    dec=readcsv(OUT/'planning_gain_decomposition_by_scenario.csv')
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    x=np.arange(4)
    for ax,baseline,title in zip(axs,['zeroshot','planning_only'],['Zero-shot minus OEL-AD','Planning-only minus OEL-AD']):
        rr={r['scenario']:r for r in dec if r['baseline']==baseline}
        parts=[('oracle_candidate_gain_m','Oracle candidate gain','#5d91c1'),('selection_regret_reduction_m','Selection regret reduction','#52a48a')]
        pos=np.zeros(4);neg=np.zeros(4)
        for key,label,col in parts:
            vals=np.array([float(rr[c][key]) for c in CATEGORIES]);bottom=np.where(vals>=0,pos,neg)
            ax.bar(x,vals,bottom=bottom,color=col,width=.6,label=label)
            pos+=np.maximum(vals,0);neg+=np.minimum(vals,0)
        total=np.array([float(rr[c]['selected_L2_gain_m']) for c in CATEGORIES])
        ax.scatter(x,total,c='black',marker='D',s=25,label='Observed total gain',zorder=5)
        ax.axhline(0,c='black',lw=.7);ax.set_xticks(x,CATEGORIES);ax.set(title=title,ylabel='Reduction in Avg L2 (m)');ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Algebraic decomposition of output error | Not causal fractions',fontsize=11)
    save(fig,'planning_gain_decomposition')
    counter=readcsv(OUT/'mode_index_interventions_by_scenario.csv')
    fig,axs=plt.subplots(2,4,figsize=(15,7))
    matrices=[]
    for baseline in ['zeroshot','planning_only']:
        for cat in CATEGORIES:
            models=[baseline,'oel']
            matrices.append(np.array([[float(next(r['counterfactual_Avg_L2_m'] for r in counter if r['scenario']==cat and r['candidate_model']==a and r['mode_index_from_model']==b)) for b in models] for a in models]))
    vmax=max(a.max() for a in matrices)
    for ax,matrix,(baseline,cat) in zip(axs.flat,matrices,[(b,c) for b in ['zeroshot','planning_only'] for c in CATEGORIES]):
        names=[NAMES[METHODS.index(baseline)],'OEL-AD']
        im=ax.imshow(matrix,vmin=0,vmax=vmax,cmap='YlGnBu')
        for a in range(2):
            for b in range(2):ax.text(b,a,f'{matrix[a,b]:.3f} m\n'+('observed' if a==b else 'index swap'),ha='center',va='center',fontsize=9,color='white' if matrix[a,b]>.65*vmax else 'black')
        ax.set_xticks([0,1],names,fontsize=8);ax.set_yticks([0,1],names,fontsize=8);ax.set(title=cat,xlabel='Selected-mode index from',ylabel='Candidate trajectories from')
    fig.suptitle('Output-level selected-index swaps | Identical fixed anchors verified; no feature intervention',fontsize=11)
    fig.tight_layout(rect=(0,0,.94,.95));cax=fig.add_axes([.95,.16,.012,.65]);fig.colorbar(im,cax=cax,label='Avg planning L2 (m)')
    for suffix in ['pdf','png']:fig.savefig(FIG/('mode_index_interventions.'+suffix),dpi=180)
    plt.close(fig)
    support=readcsv(OUT/'rescore_support_by_scenario.csv');idx={(r['scenario'],r['method']):r for r in support}
    fig,axs=plt.subplots(1,2,figsize=(12,4.6))
    grouped(axs[0],idx,'has_zero_score_mode_pct','Frames with at least one saved zero-score mode','Fraction of frames (%)')
    grouped(axs[1],idx,'no_detection_above_rescore_threshold_pct','No detection reaches the rescore threshold (0.5)','Fraction of frames (%)')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=9)
    fig.suptitle('Observed collision-rescore support | Diagnostic evidence, not a controlled no-rescore ablation',fontsize=11)
    save(fig,'rescore_support',bottom=.12)
    print('Saved 5 diagnostic figure pairs under',FIG,flush=True)


if __name__=='__main__':main()
