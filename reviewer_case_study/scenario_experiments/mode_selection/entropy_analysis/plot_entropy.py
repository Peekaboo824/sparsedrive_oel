#!/usr/bin/env python
"""Plots of post-rescore entropy and matched planning selection diagnostics."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_entropy import OUT,MODE,METHODS,CATEGORIES,readcsv
NAMES=['Zero-shot','Planning-only','OEL-AD'];COLORS=['#7a8290','#df9344','#258a85']
FIG=OUT/'figures'


def save(fig,name,bottom=.1):
    fig.tight_layout(rect=(0,bottom,1,.94))
    for suffix in ['png','pdf']:fig.savefig(FIG/(name+'.'+suffix),dpi=180)
    plt.close(fig)


def curve(ax,bins,subset,category,key,ci=False):
    for m,name,col in zip(METHODS,NAMES,COLORS):
        rr=sorted([r for r in bins if r['subset']==subset and r['scenario']==category and r['method']==m],key=lambda r:int(r['entropy_quintile']))
        x=np.array([int(r['entropy_quintile']) for r in rr]);y=np.array([float(r[key]) for r in rr])
        if ci:
            prefix='regret' if key=='mean_regret_m' else 'oracle_hit'
            lo=np.array([float(r.get(prefix+'_ci_low') or r[key]) for r in rr]);hi=np.array([float(r.get(prefix+'_ci_high') or r[key]) for r in rr])
            ax.errorbar(x,y,yerr=np.stack([np.maximum(0,y-lo),np.maximum(0,hi-y)]),color=col,marker='o',lw=1.6,capsize=2,label=name)
        else:ax.plot(x,y,'-o',c=col,lw=1.6,label=name)
    ax.set_xticks(range(1,6),['Q1\nlow','Q2','Q3','Q4','Q5\nhigh']);ax.grid(alpha=.2)


def main():
    FIG.mkdir(exist_ok=True)
    bins=readcsv(OUT/'entropy_quintiles.csv');summary=readcsv(OUT/'entropy_selection_by_scenario.csv')
    full={(r['scenario'],r['method']):r for r in summary if r['subset']=='all_frames'}
    fig,axs=plt.subplots(2,4,figsize=(17,8))
    for j,cat in enumerate(CATEGORIES):
        curve(axs[0,j],bins,'all_frames',cat,'mean_regret_m',ci=True)
        curve(axs[1,j],bins,'all_frames',cat,'oracle_hit_pct',ci=True)
        axs[0,j].set(title=cat+' | N='+full[(cat,'oel')]['n_frames'],ylabel='Mean selection regret (m)' if j==0 else None)
        axs[1,j].set(ylabel='Oracle hit rate (%)' if j==0 else None,xlabel='Within-model entropy quintile',ylim=(-2,102))
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=10)
    fig.suptitle('Post-rescore entropy vs regret and selection | Quintiles within each method/road; scene-bootstrap 95% CI',fontsize=12)
    save(fig,'entropy_regret_selection_quintiles',bottom=.12)
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    for ax,key,title in zip(axs,['rho_entropy_vs_regret','rho_entropy_vs_oracle_hit'],['Entropy vs selection regret','Entropy vs oracle hit']):
        matrix=np.array([[float(full[(cat,m)][key]) for cat in CATEGORIES] for m in METHODS])
        im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
        for i in range(3):
            for j in range(4):ax.text(j,i,f'{matrix[i,j]:+.3f}',ha='center',va='center',color='white' if abs(matrix[i,j])>.55 else 'black',fontsize=12)
        ax.set_xticks(range(4),CATEGORIES);ax.set_yticks(range(3),NAMES);ax.set_title(title)
    fig.suptitle('Within-model Spearman correlations | Post-rescore entropy; descriptive road groups',fontsize=12)
    fig.tight_layout(rect=(0,.02,.92,.9));cax=fig.add_axes([.94,.18,.015,.6]);fig.colorbar(im,cax=cax,label='Spearman rho')
    for suffix in ['png','pdf']:fig.savefig(FIG/('entropy_selection_correlations.'+suffix),dpi=180)
    plt.close(fig)
    pairs=readcsv(OUT/'paired_entropy_changes.csv')
    pairsummary={(r['scenario'],r['baseline']):r for r in readcsv(OUT/'paired_entropy_changes_by_scenario.csv') if r['subset']=='all_frames'}
    ymin=min(float(r['regret_reduction_m']) for r in pairs);ymax=max(float(r['regret_reduction_m']) for r in pairs)
    fig,axs=plt.subplots(2,4,figsize=(17,8))
    for row,baseline in enumerate(METHODS[:2]):
        for col,cat in enumerate(CATEGORIES):
            ax=axs[row,col];rr=[r for r in pairs if r['baseline']==baseline and (cat=='All' or r['scenario']==cat)]
            for flag,color,label in [('False','#6689a6','Baseline has no zero-score mode'),('True','#d78342','Baseline has zero-score modes')]:
                ss=[r for r in rr if r['baseline_has_zero_score']==flag]
                ax.scatter([float(r['entropy_reduction_nat']) for r in ss],[float(r['regret_reduction_m']) for r in ss],s=6,alpha=.3,color=color,label=label,rasterized=True)
            ax.axvline(0,c='black',lw=.8);ax.axhline(0,c='black',lw=.8);ax.grid(alpha=.15)
            value=float(pairsummary[(cat,baseline)]['rho_entropy_reduction_vs_regret_reduction'])
            ax.set(xlim=(-np.log(6)-.05,np.log(6)+.05),ylim=(ymin-.15,ymax+.15),title=cat+f' | rho={value:+.3f}')
            if col==0:ax.set_ylabel(NAMES[METHODS.index(baseline)]+' minus OEL\nRegret reduction (m)')
            if row==1:ax.set_xlabel('Entropy reduction (nats)')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,fontsize=9)
    fig.suptitle('Same-token changes | Positive x: OEL lower entropy; positive y: OEL lower regret',fontsize=12)
    save(fig,'paired_entropy_change_vs_regret',bottom=.12)
    raw=dict(np.load(OUT/'entropy_probabilities.npz'))
    fig,axs=plt.subplots(2,2,figsize=(12,8.6));width=.25;x=np.arange(4)
    for mi,(m,name,color) in enumerate(zip(METHODS,NAMES,COLORS)):
        axs[0,0].hist(raw['post_entropy_nat'][mi],bins=np.linspace(0,np.log(6),50),histtype='step',color=color,label=name,log=True,lw=1.6)
        axs[0,1].bar(x+(mi-1)*width,[float(full[(cat,m)]['mean_post_entropy_nat']) for cat in CATEGORIES],width,color=color,label=name)
    axs[0,0].set(title='All frames: observed entropy distribution',xlabel='Post-rescore entropy (nats)',ylabel='Frame count (log scale)')
    axs[0,0].axvline(.2,c='black',ls='--',lw=.8)
    axs[0,1].set_xticks(x,CATEGORIES);axs[0,1].set(title='Mean entropy by road',ylabel='Entropy (nats)',ylim=(0,1.95));axs[0,1].axhline(np.log(6),c='black',ls='--',lw=.8)
    curve(axs[1,0],bins,'common_three_models_no_zero','All','mean_regret_m',ci=True)
    curve(axs[1,1],bins,'common_three_models_no_zero','All','oracle_hit_pct',ci=True)
    axs[1,0].set(title='Same 2,475 frames: all methods have no zero modes',ylabel='Mean selection regret (m)',xlabel='Within-model entropy quintile')
    axs[1,1].set(title='Same 2,475 frames: selection quality',ylabel='Oracle hit rate (%)',xlabel='Within-model entropy quintile',ylim=(-2,102))
    handles,labels=axs[0,1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3)
    fig.suptitle('Entropy distribution and matched no-zero-score sensitivity | Entropy is not a GT-error measure',fontsize=12)
    save(fig,'entropy_distribution_and_sensitivity',bottom=.12)
    print('Saved four entropy figure pairs under',FIG,flush=True)


if __name__=='__main__':main()
