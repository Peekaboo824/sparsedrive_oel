#!/usr/bin/env python
"""Publication figures and scene-cluster CIs from actual per-frame results only."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch,Patch
from matplotlib.ticker import MaxNLocator
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent
CATS=['All','Straight','Curved','Intersection']
METHODS=['source','zeroshot','planning_only','oel']
NAMES=['Source reference*','Zero-shot','Planning-only','OEL-AD']
COLORS=['#A4ABB2','#CE7956','#6B8DAF','#3C9386']


def read(path):return list(csv.DictReader(open(path)))

def write(path,rows):
 with open(path,'w') as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(rows,prefix,setting):
 result=[]
 for cat in CATS:
  rr=[r for r in rows if cat=='All' or r['scenario']==cat];scenes=sorted({r['scene_token'] for r in rr});si={s:j for j,s in enumerate(scenes)};ids=np.array([si[r['scene_token']] for r in rr]);n=np.bincount(ids,minlength=len(scenes))
  # Resample entire scenes, then calculate the frame-weighted mean. Same draws
  # for both metrics and methods within each city/road subset.
  rng=np.random.RandomState(0);draws=rng.randint(len(scenes),size=(1000,len(scenes)));weights=np.zeros((1000,len(scenes)),dtype=int)
  for j,draw in enumerate(draws):weights[j]=np.bincount(draw,minlength=len(scenes))
  r={'scenario':cat,'setting':setting,'domain':'Singapore' if setting=='source' else 'Boston','split_role':'training-scene reference' if setting=='source' else 'held-out target validation','n_frames':len(rr),'n_scenes':len(scenes),'bootstrap_replicates':1000}
  for metric in ['Avg_L2_m','Avg_Collision_pct']:
   values=np.array([float(x[prefix+'_'+metric]) for x in rr]);sums=np.bincount(ids,weights=values,minlength=len(scenes));boot=(weights@sums)/(weights@n);lo,hi=np.percentile(boot,[2.5,97.5]);r[metric]=float(values.mean());r[metric+'_ci_low']=float(lo);r[metric+'_ci_high']=float(hi)
  result.append(r)
 return result


def brace(ax,x0,x1,y,text,label_y=None):
 """Downward curly brace in blended data/axes coordinates (vector output)."""
 mid=(x0+x1)/2;h=.035;d=(x1-x0)*.10
 verts=[(x0,y),(x0,y-h*.6),(mid-d,y-h*.4),(mid-d,y-h*.5),(mid-d,y-h*.9),(mid,y-h*.6),(mid,y-h*1.3),(mid,y-h*.6),(mid+d,y-h*.9),(mid+d,y-h*.5),(mid+d,y-h*.4),(x1,y-h*.6),(x1,y)]
 codes=[MplPath.MOVETO]+[MplPath.CURVE4]*12
 patch=PathPatch(MplPath(verts,codes),transform=ax.get_xaxis_transform(),clip_on=False,fill=False,lw=.75,color='#62666B');ax.add_patch(patch)
 ax.text(mid,y-.065 if label_y is None else label_y,text,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=6.8,color='#55595E')


def style():
 plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','DejaVu Serif'],'font.size':9,'axes.labelsize':9.5,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':8.5,'axes.linewidth':.65,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.dpi':400,'axes.unicode_minus':False})


def save(fig,base):
 for ext in ['png','pdf','svg']:fig.savefig(str(base)+'.'+ext,dpi=400,facecolor='white')
 plt.close(fig)


def plot(rows,preview=False,annotated=False):
 style();lookup={(r['scenario'],r['setting']):r for r in rows};methods=METHODS[1:] if preview else METHODS
 colors=COLORS[1:] if preview else COLORS;names=NAMES[1:] if preview else NAMES
 fig,axs=plt.subplots(1,2,figsize=((12.6,4.75) if annotated else (8.6,3.8)));fig.subplots_adjust(left=.065,right=.985,bottom=.30,top=.82,wspace=.25)
 width=.165 if not preview else .21;x=np.arange(4);offsets=(np.arange(len(methods))-(len(methods)-1)/2)*width
 for ai,(ax,metric,label) in enumerate(zip(axs,['Avg_L2_m','Avg_Collision_pct'],['Average planning L2 (m)','Average collision rate (%)'])):
  top=0.
  for mi,(m,color,off) in enumerate(zip(methods,colors,offsets)):
   rr=[lookup[(cat,m)] for cat in CATS];v=np.array([r[metric] for r in rr]);lo=np.array([r[metric+'_ci_low'] for r in rr]);hi=np.array([r[metric+'_ci_high'] for r in rr]);top=max(top,hi.max())
   bars=ax.bar(x+off,v,width*.89,color=color,edgecolor='white',linewidth=.6,zorder=3,hatch='///' if m=='source' else None,label=names[mi])
   ax.errorbar(x+off,v,yerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt='none',ecolor='#34383C',elinewidth=.65,capsize=2,capthick=.65,zorder=4)
   if annotated:
    for xi,vi,high in zip(x+off,v,hi):ax.annotate(f'{vi:.2f}',(xi,high),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=8,color='#33363A')
  ax.set_xlim(-.58,3.58);ax.set_ylim(0,max(top*1.18,.05));ax.set_ylabel(label,labelpad=7);ax.set_title('(a) Planning accuracy' if ai==0 else '(b) Collision rate',loc='left',pad=15,fontweight='semibold')
  ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=4));ax.set_axisbelow(True);ax.grid(axis='y',color='#DEE1E4',lw=.55);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.spines['left'].set_color('#777C82');ax.spines['bottom'].set_color('#777C82');ax.tick_params(length=3,width=.65,color='#777C82');ax.set_xticks(x);ax.set_xticklabels(CATS);ax.tick_params(axis='x',length=0,pad=42 if not preview else 8)
  if not preview:
   for xx in x:
    brace(ax,xx+offsets[0]-width*.43,xx+offsets[0]+width*.43,-.045,'SG*')
    brace(ax,xx+offsets[1]-width*.43,xx+offsets[3]+width*.43,-.045,'Boston')
 fig.legend(handles=[Patch(facecolor=c,edgecolor='#FFFFFF',hatch='///' if m=='source' else None,label=n) for c,m,n in zip(colors,methods,names)],loc='upper center',bbox_to_anchor=(.52,.98),ncol=len(methods),frameon=False,handlelength=1.6,handleheight=1.05,columnspacing=1.8,fontsize=9)
 foot='Error bars: 95% scene-bootstrap confidence intervals. Avg = mean of cumulative 1 s, 2 s, and 3 s metrics.'
 if not preview:foot='* SG: Singapore source training-scene reference (not held-out). Boston: target validation.\n'+foot
 fig.text(.065,.025,foot,ha='left',va='bottom',fontsize=7.2,color='#55595E',linespacing=1.5)
 dest=OUT/'target_style_preview' if preview else SCENARIO/('figures/experiment1_planning_annotated' if annotated else 'figures/experiment1_planning');save(fig,dest)
 if preview or annotated:return
 # Alternative layout: deployment on x, road forms as color, one clear brace per domain.
 roadcolors=['#52667A','#7BA4BC','#D4A158','#5B9A88'];fig,axs=plt.subplots(1,2,figsize=(9.6,3.9));fig.subplots_adjust(left=.065,right=.985,bottom=.32,top=.82,wspace=.22)
 for ai,(ax,metric,label) in enumerate(zip(axs,['Avg_L2_m','Avg_Collision_pct'],['Average planning L2 (m)','Average collision rate (%)'])):
  top=0
  for ci,(cat,color) in enumerate(zip(CATS,roadcolors)):
   rr=[lookup[(cat,m)] for m in METHODS];v=np.array([r[metric] for r in rr]);lo=np.array([r[metric+'_ci_low'] for r in rr]);hi=np.array([r[metric+'_ci_high'] for r in rr]);top=max(top,hi.max());xx=x+(ci-1.5)*.17
   ax.bar(xx,v,.15,color=color,edgecolor='white',linewidth=.6,zorder=3);ax.errorbar(xx,v,yerr=[v-lo,hi-v],fmt='none',ecolor='#34383C',elinewidth=.65,capsize=2,capthick=.65,zorder=4)
  ax.set_xticks(x);ax.set_xticklabels(['Source*','Zero-shot','Planning-only','OEL-AD']);ax.set_xlim(-.55,3.55);ax.set_ylim(0,top*1.1);ax.set_ylabel(label);ax.set_title('(a) Planning accuracy' if ai==0 else '(b) Collision rate',loc='left',pad=15,fontweight='semibold');ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.set_axisbelow(True);ax.grid(axis='y',color='#DEE1E4',lw=.55)
  for side in ['top','right']:ax.spines[side].set_visible(False)
  ax.tick_params(axis='x',length=0,pad=8);brace(ax,-.36,.36,-.17,'Singapore (source*)',label_y=-.23);brace(ax,.64,3.36,-.17,'Boston (target)',label_y=-.23)
 fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(roadcolors,CATS)],loc='upper center',bbox_to_anchor=(.52,.98),ncol=4,frameon=False,fontsize=10,columnspacing=2)
 fig.text(.065,.02,foot,ha='left',va='bottom',fontsize=7.2,color='#55595E',linespacing=1.5);save(fig,SCENARIO/'figures/experiment1_planning_by_deployment')


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--preview-target',action='store_true');args=parser.parse_args();target=read(SCENARIO/'per_frame_planning.csv');assert len(target)==3159
 rows=[]
 if not args.preview_target:
  validation=json.loads((OUT/'source_metric_validation.json').read_text());assert validation['finished'] and validation['n_evaluated_complete_GT_frames']==13066
  source=read(OUT/'source_per_frame_planning.csv');assert len(source)==13066
  rows+=summarize(source,'corrected','source');write(OUT/'source_summary_by_scenario.csv',rows)
 for m in METHODS[1:]:rows+=summarize(target,m,m)
 if not args.preview_target:
  write(OUT/'combined_domain_planning.csv',rows)
  wide=[];lookup={(r['scenario'],r['setting']):r for r in rows}
  for cat in CATS:
   r={'scenario':cat,'n_source_frames':lookup[(cat,'source')]['n_frames'],'n_target_frames':lookup[(cat,'oel')]['n_frames']}
   for m in METHODS:
    for metric in ['Avg_L2_m','Avg_Collision_pct']:r[m+'_'+metric]=lookup[(cat,m)][metric]
   wide.append(r)
  write(SCENARIO/'manuscript_planning_table_with_source.csv',wide)
 plot(rows,args.preview_target)
 if not args.preview_target:plot(rows,annotated=True)
 print('PLOT COMPLETE',json.dumps(rows,indent=2))


if __name__=='__main__':main()
