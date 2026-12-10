#!/usr/bin/env python
"""Standalone vector figures from the actual recorded gradient/step diagnostics."""
import csv,json,sys,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent;FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
ARMS=['no_update','plan_only','evo_only','joint']
NAMES={'no_update':'No update','plan_only':'Planning only','evo_only':'Evo only','joint':'Planning + 0.5 Evo','evo_shared_only':'Evo shared parameters','evo_motion_output_only':'Evo motion output only'}
COLORS=['#718096','#dc9341','#218c83','#8762a2']


def read(name):return list(csv.DictReader(open(OUT/name)))
def val(x,default=np.nan):return float(x) if x not in ['',None] else default

def save(fig,name,folder=FIG):
    folder.mkdir(exist_ok=True,parents=True)
    for suffix in ['pdf','png']:fig.savefig(folder/(name+'.'+suffix),dpi=170,bbox_inches='tight')
    plt.close(fig)


def dependency():
    mermaid='''flowchart LR
    I[Current image] --> B[Shared backbone and FPN]
    B --> D[Detection features and anchor embedding]
    B --> M[Map features and anchor embedding]
    B --> E[Ego image encoder]
    D --> S[Shared temporal / agent / map attention + FFN]
    M --> S
    E --> S
    S --> MQ[Agent feature slice + motion anchor query]
    S --> PQ[Ego feature slice + planning anchor query]
    MQ --> MR[Motion regression output]
    MQ --> MC[Motion class scores]
    D --> DC[Detection class scores]
    DC -. hard confidence Top-K indices .-> S
    DC --> R
    M --> MAPC[Map class scores]
    MAPC -. hard confidence Top-K indices .-> S
    PQ --> PC[Planning classification output]
    PQ --> PR[Planning regression and status outputs]
    PC --> LP[Native Planning Loss]
    PR --> LP
    D --> XY[Current detection xy]
    MR --> C[First offset + current xy, pose transform]
    XY --> C
    C --> LE[Native Evo L1 Loss]
    N[Next image] --> NG[Live backbone then deep-copied eval head under no_grad]
    NG --> PT[Detached next-frame pseudo detection]
    PT --> LE
    PC -. hard entropy gate; no gradient through decision .-> LE
    S -. attention hard Top-K; no gradient through indices .-> C
    MC[Motion class scores] -. mode argmax; no gradient .-> C
    PC --> R[Inference collision re-score]
    PR --> R
    D --> R
    MR --> R
    R --> F[Argmax final trajectory]
'''
    (OUT/'dependency_graph.mmd').write_text(mermaid)
    fig=plt.figure(figsize=(19,10));ax=fig.add_axes([.02,.23,.96,.70]);ax.set(xlim=(0,24),ylim=(0,10));ax.axis('off')
    boxes={'image':(1.8,5.5,'Current images'),'visual':(5.6,5.5,'Backbone + FPN'),'det':(9.5,6.7,'Detection features\n+ anchor embedding'),'map':(9.5,4.8,'Map features\n+ anchor embedding'),'ego':(9.5,2.9,'Ego image encoder'),
           'shared':(13.4,5.2,'Shared temporal / agent /\nmap attention + FFN/norm'),'motion':(17.4,6.8,'Motion query\n+ regression output'),'plan':(17.4,3.4,'Planning query\n+ cls / reg / status outputs'),
           'evo':(21.8,7.0,'L_evo: current xy + first offset\npose transform, match, L1'),'loss':(21.8,3.4,'L_plan: native cls + reg + status'),
           'next':(1.8,9.0,'Next images'),'teacherback':(5.6,9.0,'Live backbone\nunder no_grad'),'teacher':(10.0,9.0,'Deep-copied eval head\nunder no_grad'),'pseudo':(17.0,9.0,'Detached pseudo detection')}
    for name,(x,y,text) in boxes.items():
        color='#dcebe9' if name in ['visual','det','map','ego','shared'] else '#eee6f3' if name in ['evo','loss'] else '#f0f2f5'
        ax.add_patch(FancyBboxPatch((x-1.65,y-.52),3.3,1.04,boxstyle='round,pad=.05',fc=color,ec='#566472',lw=1.1));ax.text(x,y,text,ha='center',va='center',fontsize=8.5)
    def edge(a,b,style='-',rad=0.,label=None):
        x,y,_=boxes[a];xx,yy,_=boxes[b]
        arrow=FancyArrowPatch((x+1.68,y),(xx-1.68,yy),arrowstyle='-|>',mutation_scale=10,lw=1.2,color='#4b5966',linestyle=style,connectionstyle=f'arc3,rad={rad}');ax.add_patch(arrow)
        if label:ax.text((x+xx)/2,(y+yy)/2+.12,label,fontsize=7.5,ha='center',bbox=dict(fc='white',ec='none',alpha=.9))
    for a,b in [('image','visual'),('visual','det'),('visual','map'),('visual','ego'),('det','shared'),('map','shared'),('ego','shared'),('shared','motion'),('shared','plan'),('motion','evo'),('plan','loss'),('next','teacherback'),('teacherback','teacher'),('teacher','pseudo')]:edge(a,b)
    edge('pseudo','evo','--',rad=.1,label='stop-gradient target')
    edge('det','evo','--',rad=-.28,label='current box xy also enters Evo')
    ax.text(13.4,1.2,'Discrete entropy gate, attention Top-K, motion argmax and nearest-neighbor indices do not carry gradients.\nMotion trajectory outputs do not feed the raw Planning classification branch.',ha='center',fontsize=10)
    ax2=fig.add_axes([.06,.04,.88,.16]);ax2.axis('off')
    xx=[.05,.37,.70];texts=['Raw Planning logits\n+ six candidate trajectories','Collision-aware re-scoring\nuses Detection / Motion outputs','Argmax final trajectory']
    for x,text in zip(xx,texts):ax2.add_patch(FancyBboxPatch((x,.25),.25,.5,boxstyle='round,pad=.02',fc='#fff0d4',ec='#947a48'));ax2.text(x+.125,.5,text,ha='center',va='center',fontsize=10)
    for a,b in zip(xx,xx[1:]):ax2.annotate('',xy=(b-.02,.5),xytext=(a+.27,.5),arrowprops=dict(arrowstyle='->',lw=1.3))
    ax2.set_title('Inference selection path, recorded separately from raw scores',fontsize=11)
    fig.suptitle('Current-code parameter dependencies | Forward graph verified from source and measured backward paths',fontsize=14)
    save(fig,'parameter_dependency_graph')


def gradients():
    rows=read('module_gradients.csv');groups=list(dict.fromkeys(r['group'] for r in rows));labels=[g.replace('_',' ') for g in groups]
    cov=np.full((len(groups),2),np.nan);norm=np.full_like(cov,np.nan);cos=np.full((len(groups),1),np.nan);texts={}
    for i,g in enumerate(groups):
        rr=[r for r in rows if r['group']==g]
        for j,loss in enumerate(['plan','evo']):
            if not int(rr[0]['trainable_parameter_tensors']):texts[(i,j)]='frozen';continue
            if all(int(r[loss+'_none_tensors'])==int(r['trainable_parameter_tensors']) for r in rr):texts[(i,j)]='None';cov[i,j]=0;continue
            cov[i,j]=np.mean([val(r[loss+'_nonzero_tensor_coverage_pct']) for r in rr]);mean=np.mean([val(r[loss+'_grad_norm']) for r in rr]);norm[i,j]=np.log10(mean) if mean>0 else np.nan;texts[(i,j)]=f'{cov[i,j]:.0f}%'
        cc=[val(r['shared_gradient_cosine']) for r in rr if r['shared_gradient_cosine']!=''];cos[i,0]=np.mean(cc) if cc else np.nan
    fig,axs=plt.subplots(1,3,figsize=(14,12),gridspec_kw={'width_ratios':[2,2,1]})
    a=axs[0].imshow(cov,aspect='auto',vmin=0,vmax=100,cmap='YlGnBu');b=axs[1].imshow(norm,aspect='auto',cmap='viridis');c=axs[2].imshow(cos,aspect='auto',vmin=-1,vmax=1,cmap='RdBu_r')
    for ax in axs:ax.set_yticks(range(len(groups)))
    axs[0].set_yticklabels(labels,fontsize=9)
    for ax in axs[1:]:ax.set_yticklabels([])
    for ax in axs[:2]:ax.set_xticks([0,1],['L_plan','L_evo'])
    axs[2].set_xticks([0],['Shared cosine'])
    for i in range(len(groups)):
        for j in range(2):
            axs[0].text(j,i,texts.get((i,j),''),ha='center',va='center',fontsize=8,color='white' if cov[i,j]>60 else 'black')
            if np.isfinite(norm[i,j]):axs[1].text(j,i,f'{10**norm[i,j]:.3g}',ha='center',va='center',fontsize=8,color='white' if norm[i,j]<.5 else 'black')
            else:axs[1].text(j,i,texts.get((i,j),'N/A'),ha='center',va='center',fontsize=8)
        axs[2].text(0,i,f'{cos[i,0]:+.3f}' if np.isfinite(cos[i,0]) else 'N/A',ha='center',va='center',fontsize=8)
    axs[0].set_title('Nonzero trainable tensor coverage');axs[1].set_title('Mean raw gradient L2 norm (log color)');axs[2].set_title('Mean per-pair shared cosine')
    fig.colorbar(a,ax=axs[0],fraction=.04,pad=.03);fig.colorbar(b,ax=axs[1],fraction=.04,pad=.03);fig.colorbar(c,ax=axs[2],fraction=.08,pad=.04)
    fig.suptitle('Actual gradient flow | 3 valid training pairs / 8 Evo matches | None, zero and frozen remain distinct',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.97));save(fig,'module_gradient_flow')


def step_figures():
    rows=read('validation_step_metrics.csv');noise=read('no_update_repeat_noise.csv');bound=max(val(r['raw_fixed_margin_noise_range']) for r in noise)
    fig,ax=plt.subplots(figsize=(10,5));rng=np.random.RandomState(2)
    for j,arm in enumerate(ARMS[1:]):
        rr=[r for r in rows if r['arm']==arm];values=np.array([val(r['delta_fixed_GT_best_margin']) for r in rr])
        for trial,color in zip([0,1,2],COLORS[:3]):
            subset=[r for r in rr if int(r['trial'])==trial];y=[val(r['delta_fixed_GT_best_margin']) for r in subset]
            ax.scatter(j+rng.uniform(-.13,.13,len(y)),y,c=color,s=28,label='Training direction '+str(trial) if j==0 else None)
        ax.scatter(j,values.mean(),c='black',s=80,marker='_',linewidths=3,zorder=4)
    ax.axhspan(-bound,bound,color='gray',alpha=.14,label='Observed no-update margin replay range');ax.axhline(0,c='black',lw=1);ax.set_xticks(range(3),[NAMES[a] for a in ARMS[1:]])
    ax.set(ylabel='Paired change in fixed GT-best raw-logit margin',title='One-step margin changes | 3 train pairs x 9 heldout frames; positive is favorable');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();save(fig,'gt_best_score_margin_changes')
    fig,axs=plt.subplots(1,2,figsize=(12,4.8));rng=np.random.RandomState(4)
    for ax,key,title in zip(axs,['delta_raw_regret_m','delta_post_regret_m'],['Raw argmax selection','After native collision re-scoring']):
        for j,arm in enumerate(ARMS[1:]):
            y=np.array([val(r[key]) for r in rows if r['arm']==arm]);ax.scatter(j+rng.uniform(-.12,.12,len(y)),y,s=22,color=COLORS[j+1]);ax.scatter(j,y.mean(),c='black',marker='D',s=38)
        ax.axhline(0,c='black',lw=1);ax.set_xticks(range(3),[NAMES[a] for a in ARMS[1:]],rotation=8);ax.set(title=title,ylabel='Paired regret change (m); negative is favorable');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Selection regret changes | Zero raw/post mode flips among the 27 paired evaluations per condition',fontsize=11)
    fig.tight_layout();save(fig,'selection_regret_changes')
    direct=read('raw_margin_directional_derivatives.csv');y=np.array([val(r['predicted_margin_change_along_Evo_step']) for r in direct]);fig,ax=plt.subplots(figsize=(12,4.6))
    ax.bar(np.arange(len(y)),y,color=['#2b9283' if v>0 else '#bb6e64' for v in y]);ax.axhline(0,c='black',lw=.8)
    ax.set_xticks(np.arange(len(y)),[r['scenario']+'\n'+r['sample_token'][:8] for r in direct],fontsize=8)
    ax.set(ylabel='Local predicted raw-margin change: grad(margin) dot Evo step',title='Direct autograd score-path check | 9 heldout frames; detached native warmup caches');ax.grid(axis='y',alpha=.2);fig.tight_layout();save(fig,'raw_margin_directional_derivatives')
    fig,ax=plt.subplots(figsize=(10,4.5));arms=['evo_only','evo_shared_only','evo_motion_output_only'];values=[max(val(r['raw_logits_Linf_change']) for r in rows if int(r['trial'])==0 and r['arm']==a) for a in arms]
    ax.bar(range(3),values,color=['#258a85','#4f879f','#d89646']);ax.axhline(max(val(r['raw_logits_noise_range']) for r in noise),c='gray',ls='--',label='Max observed no-update logit replay range')
    ax.set_xticks(range(3),[NAMES[a] for a in arms]);ax.set(ylabel='Max raw-logit change over 9 heldout frames',title='Trial 0 path-restricted updates | Finite changes include CUDA replay variability');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout();save(fig,'shared_parameter_controls')


def cases():
    rows=read('validation_step_metrics.csv');raw=torch.load(OUT/'validation_outputs.pt',map_location='cpu');lookup={(r['trial'],r['arm'],r['sample_token']):r for r in raw};chosen=[]
    palette=plt.get_cmap('tab10')(np.arange(6))
    for cat in ['Straight','Curved','Intersection']:
        rr=[r for r in rows if r['arm']=='evo_only' and r['scenario']==cat];r=max(rr,key=lambda x:abs(val(x['delta_fixed_GT_best_margin'])));trial=int(r['trial']);token=r['sample_token'];chosen.append(r)
        records=[lookup[(trial,a,token)] for a in ARMS];baseline=records[0];allxy=np.concatenate([x['planning'].reshape(-1,2) for x in records]+[baseline['GT'],np.zeros((1,2))]);lo=allxy.min(0)-2;hi=allxy.max(0)+2
        fig,axs=plt.subplots(3,4,figsize=(17,11),gridspec_kw={'height_ratios':[2,1,1]})
        for col,(arm,x) in enumerate(zip(ARMS,records)):
            k=int(x['raw_logits'].argmax());kp=int(x['post_logits'].argmax());gtbest=int(baseline['candidate_errors'].argmin())
            for mode in range(6):
                trajectory=np.r_[np.zeros((1,2)),x['planning'][mode]]
                axs[0,col].plot(trajectory[:,0],trajectory[:,1],color=palette[mode],lw=2.8 if mode==k else 1.1,alpha=1 if mode==k else .6,ls='-' if mode==k else ':')
            gt=np.r_[np.zeros((1,2)),x['GT']];axs[0,col].plot(gt[:,0],gt[:,1],'k--',lw=2.5);axs[0,col].scatter(0,0,c='black',marker='x');axs[0,col].set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=NAMES[arm],xlabel='LiDAR x (m)',ylabel='LiDAR y (m)');axs[0,col].set_aspect('equal');axs[0,col].grid(alpha=.15)
            axs[1,col].bar(range(6),x['raw_logits'],color=palette);axs[1,col].set(ylabel='Raw planning logit',xticks=range(6),xlabel='Mode index (0 based)');axs[1,col].scatter(gtbest,x['raw_logits'][gtbest],marker='*',s=110,c='black',zorder=5)
            delta=x['raw_logits']-baseline['raw_logits'];axs[2,col].bar(range(6),delta,color=palette);axs[2,col].axhline(0,c='black',lw=.7);axs[2,col].set(xticks=range(6),xlabel='Mode index',ylabel='Raw logit change vs no update')
            e=x['candidate_errors'];margin=x['raw_logits'][gtbest]-np.max(np.delete(x['raw_logits'],gtbest));axs[1,col].set_title(f'Raw/post mode {k}/{kp} | fixed GT-best {gtbest}\nMargin {margin:.6f}; regret {e[k]-e.min():.5f} m',fontsize=9)
        handles=[Line2D([],[],color=palette[j],label='Mode '+str(j)) for j in range(6)]+[Line2D([],[],color='black',ls='--',label='Human GT')]
        fig.legend(handles=handles,loc='lower center',ncol=7,fontsize=9);fig.suptitle(f'{cat} | training direction {trial} | {token}\nAll trajectories/logits are real; top: candidates (selected bold), middle: raw scores, bottom: paired score changes',fontsize=12)
        fig.tight_layout(rect=(0,.05,1,.94));folder=OUT/'cases'/token;save(fig,'six_mode_scores',folder)
    with open(OUT/'representative_cases.csv','w') as f:w=csv.DictWriter(f,chosen[0].keys());w.writeheader();w.writerows(chosen)


if __name__=='__main__':
    dependency();gradients();step_figures();cases();print('Saved gradient/path/step figures and 3 real case panels',flush=True)
