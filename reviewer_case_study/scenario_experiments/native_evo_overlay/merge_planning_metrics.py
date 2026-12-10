#!/usr/bin/env python
"""One plotting area: per-method adjacent L2/Collision bars, plus Evo markers.
Re-layout only. Existing aggregate metrics, CI, native returns and scopes are
read verbatim; no model evaluation, reaggregation, or source modifications.
"""
import csv,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb,to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent
sys.path.insert(0,str(SCENARIO/'source_domain_evaluation'))
from plot_source_comparison import brace
CATS=['All','Straight','Curved','Intersection'];METHODS=['source','zeroshot','planning_only','oel'];NAMES=['Source reference*','Zero-shot','Planning-only','OEL-AD'];SHORT=['Source*','Zero-shot','Plan-only','OEL-AD'];COLORS=['#A4ABB2','#CE7956','#6B8DAF','#3C9386']
PLANNING=SCENARIO/'source_domain_evaluation/combined_domain_planning.csv';EVO=OUT/'native_evo_by_road.csv'

def read(p):return list(csv.DictReader(open(p)))
def write(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def light(color):return to_hex(np.asarray(to_rgb(color))*.48+.52)
def style():
 plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})

def plot(planning,evo,annotated=False,coherent=False):
 style();p={(r['scenario'],r['setting']):r for r in planning};e={(r['scenario'],r['method']):r for r in evo}
 fig,ax=plt.subplots(figsize=(14.0,6.0) if annotated else (12.4,5.7));fig.subplots_adjust(left=.062,right=.815,bottom=.345,top=.79)
 colax=ax.twinx();colax.set_zorder(ax.get_zorder()+.1);colax.patch.set_visible(False)
 evoax=ax.twinx();evoax.spines['right'].set_position(('outward',58));evoax.set_zorder(ax.get_zorder()+.2);evoax.patch.set_visible(False)
 centers=np.arange(4)*1.60;method_offsets=(np.arange(4)-1.5)*.30;separation=.125;width=.108
 bar_records=[];point_records=[];l2max=0;colmax=0
 for ci,cat in enumerate(CATS):
  for mi,(method,base) in enumerate(zip(METHODS,COLORS)):
   center=centers[ci]+method_offsets[mi];r=p[(cat,method)]
   for metric,axis,color,offset in [('Avg_L2_m',ax,base,-separation/2),('Avg_Collision_pct',colax,light(base),separation/2)]:
    value=float(r[metric]);lo=float(r[metric+'_ci_low']);hi=float(r[metric+'_ci_high']);x=center+offset
    axis.bar(x,value,width,color=color,edgecolor='#FFFFFF',linewidth=.45,hatch='///' if method=='source' else None,zorder=3)
    axis.errorbar(x,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='none',ecolor='#4D545B',elinewidth=.62,capsize=1.8,capthick=.62,zorder=4)
    if annotated:axis.annotate(f'{value:.2f}',(x,hi),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=7.2,color='#41474D')
    if metric=='Avg_L2_m':l2max=max(l2max,hi)
    else:colmax=max(colmax,hi)
    bar_records.append({'scenario':cat,'method':method,'metric':metric,'unit':'m' if metric=='Avg_L2_m' else '%','x':float(x),'method_pair_center_x':float(center),'bar_value':value,'ci_low':lo,'ci_high':hi,'color':color,'axis':'left_L2' if metric=='Avg_L2_m' else 'right_Collision'})
   ax.text(center,-.095,SHORT[mi],ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=7.8,color='#464C52')
   for code,x in [('L2',center-separation/2),('Col',center+separation/2)]:ax.text(x,-.026,code,ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=6.7,color='#626970')
  # Brace covers the source pair / the target-domain six bars respectively.
  s=centers[ci]+method_offsets[0];first=centers[ci]+method_offsets[1];last=centers[ci]+method_offsets[3]
  brace(ax,s-separation/2-width*.5,s+separation/2+width*.5,-.16,'SG*',label_y=-.225)
  brace(ax,first-separation/2-width*.5,last+separation/2+width*.5,-.16,'Boston',label_y=-.225)
  ax.text(centers[ci],-.325,cat,ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=10.5,color='#15191E')
  xs=[];ys=[]
  for mi,method in enumerate(METHODS[1:],1):
   x=centers[ci]+method_offsets[mi];r=e[(cat,method)];value=float(r['All_planning_cohort_mean'] if coherent and cat=='All' else r['native_return_mean']);xs.append(x);ys.append(value);point_records.append({'scenario':cat,'method':method,'x':float(x),'native_return':value,'coherent_All':coherent,'aligned_to':'center_of_method_L2_Collision_pair'})
  evoax.plot(xs,ys,'o--',color='#22272D',linewidth=1.05,markersize=4.8,markerfacecolor='white',markeredgewidth=1.05,zorder=8,clip_on=False)
  if annotated:
   for x,value in zip(xs,ys):evoax.annotate(f'E={value:.3f}',(x,value),xytext=(0,9),textcoords='offset points',ha='center',va='bottom',fontsize=7.3,bbox={'boxstyle':'round,pad=.13','fc':'white','ec':'none','alpha':.9},zorder=9)
 ax.set_xlim(centers[0]-.77,centers[-1]+.77);ax.set_ylim(0,l2max*1.18);colax.set_ylim(0,colmax*1.18);evoax.set_ylim(0,.8)
 ax.set_ylabel('Average planning L2 (m)',labelpad=8);colax.set_ylabel('Average collision rate (%)',labelpad=9);evoax.set_ylabel('Native Evo return\n(including empty-match zeros)',labelpad=10,fontsize=9)
 ax.set_xticks([]);ax.set_axisbelow(True);ax.grid(axis='y',color='#DFE3E7',linewidth=.55)
 for a in [ax,colax,evoax]:
  a.yaxis.set_major_locator(MaxNLocator(nbins=5));a.spines['top'].set_visible(False);a.tick_params(axis='y',length=3,width=.65,labelsize=8.5)
 for side in ['left','bottom']:ax.spines[side].set_color('#777E85')
 ax.spines['right'].set_visible(False)
 for a in [colax,evoax]:
  a.spines['left'].set_visible(False);a.spines['bottom'].set_visible(False);a.spines['right'].set_color('#777E85')
 ax.set_title('Scenario-wise planning performance and native Evo return',loc='left',fontsize=11,fontweight='semibold',pad=15)
 method_legend=[Patch(facecolor=c,edgecolor='white',hatch='///' if m=='source' else None,label=n) for c,m,n in zip(COLORS,METHODS,NAMES)]
 fig.legend(handles=method_legend,loc='upper center',bbox_to_anchor=(.44,.985),ncol=4,frameon=False,fontsize=10,handlelength=1.7,columnspacing=2.1)
 metric_legend=[Patch(facecolor='#68737F',label='L2: darker bar, left axis'),Patch(facecolor='#C7CDD4',label='Collision: lighter bar, right axis'),Line2D([],[],color='#22272D',ls='--',marker='o',markerfacecolor='white',label='Native Evo: outer right axis')]
 fig.legend(handles=metric_legend,loc='upper center',bbox_to_anchor=(.44,.912),ncol=3,frameon=False,fontsize=8.8,handlelength=1.8,columnspacing=1.8)
 notes=['* SG: Singapore source training-scene reference (not held-out); Boston: target validation.','Each method: L2 followed by Collision. Error bars: 95% scene-bootstrap CI. Native Evo values retain empty-match zeros.','A lower native return alone does not establish better geometric consistency; Curved OEL-AD has no valid matches.']
 notes.append('Evo All and road groups use the same 3,159 road-labelled planning frames.' if coherent else 'Evo All: original 480-batch audit; Evo road groups: native reduction on the road-labelled planning cohort.')
 fig.text(.062,.024,'\n'.join(notes),ha='left',va='bottom',fontsize=7.8,color='#555D64',linespacing=1.45)
 stem=OUT/('experiment1_planning_combined'+('_consistent_cohort' if coherent else '')+('_annotated' if annotated else ''))
 for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=400,facecolor='white')
 plt.close(fig)
 return stem,bar_records,point_records

def main():
 snapshot={str(q):{'bytes':q.stat().st_size,'mtime_ns':q.stat().st_mtime_ns,'sha256':digest(q)} for q in [PLANNING,EVO]};planning=read(PLANNING);evo=read(EVO);assert len(planning)==16 and len(evo)==12
 backup=OUT/'previous_two_panel_figures';backup.mkdir(exist_ok=True)
 for name in ['experiment1_planning','experiment1_planning_annotated']:
  for ext in ['png','pdf','svg']:
   q=SCENARIO/'figures'/(name+'.'+ext)
   if q.exists() and not (backup/q.name).exists():shutil.copy2(q,backup/q.name)
 stem,bars,points=plot(planning,evo);annotated,_,_=plot(planning,evo,annotated=True);coherent,_,_=plot(planning,evo,coherent=True)
 write(OUT/'combined_bar_plot_data.csv',bars);write(OUT/'combined_native_point_data.csv',points)
 for original,new in [('experiment1_planning',stem),('experiment1_planning_annotated',annotated)]:
  for ext in ['png','pdf','svg']:shutil.copy2(str(new)+'.'+ext,SCENARIO/'figures'/(original+'.'+ext))
 lookup={(r['scenario'],r['setting']):r for r in planning};elook={(r['scenario'],r['method']):r for r in evo}
 assert len(bars)==32 and len(points)==12
 for cat in CATS:
  for method,base in zip(METHODS,COLORS):
   rr=[r for r in bars if r['scenario']==cat and r['method']==method];l2=next(r for r in rr if r['metric']=='Avg_L2_m');col=next(r for r in rr if r['metric']=='Avg_Collision_pct');assert l2['x']<col['x'];assert np.isclose(l2['method_pair_center_x'],(l2['x']+col['x'])/2)
   for r in rr:
    for key,src in [('bar_value',r['metric']),('ci_low',r['metric']+'_ci_low'),('ci_high',r['metric']+'_ci_high')]:assert r[key]==float(lookup[(cat,method)][src])
   assert np.all(np.asarray(to_rgb(col['color']))>=np.asarray(to_rgb(l2['color']))) and col['color']!=l2['color']
   if method!='source':
    p=next(r for r in points if r['scenario']==cat and r['method']==method);assert p['x']==l2['method_pair_center_x'] and p['native_return']==float(elook[(cat,method)]['native_return_mean'])
 from PIL import Image
 for s in [stem,annotated,coherent]:
  with Image.open(str(s)+'.png') as im:im.verify()
  assert Path(str(s)+'.pdf').read_bytes().startswith(b'%PDF') and '<svg' in Path(str(s)+'.svg').read_text()
 for q,v in snapshot.items():assert Path(q).stat().st_size==v['bytes'] and Path(q).stat().st_mtime_ns==v['mtime_ns'] and digest(q)==v['sha256']
 result={'status':'passed','single_plotting_area':True,'bar_count':32,'native_marker_count':12,'metric_order_within_each_method':['L2','Collision'],'same_method_hue_and_lighter_collision_shade':True,'L2_and_collision_have_separate_unit_axes':True,'native_Evo_uses_outer_right_axis':True,'native_points_aligned_with_method_pair_centers':True,'all_32_bar_values_and_CIs_preserved':True,'all_12_native_returns_preserved':True,'input_CSV_hashes_unchanged':True,'old_two_panel_files_backed_up':str(backup),'outputs':[str(stem),str(annotated),str(coherent)],'input_manifest':snapshot}
 (OUT/'combined_plot_validation.json').write_text(json.dumps(result,indent=2))
 (OUT/'combined_plot_summary.md').write_text('\n'.join(['# L2 / Collision 合并为单图','',
 '- 一个绘图区域，All / Straight / Curved / Intersection四组；每组依次Source、Zero-shot、Planning-only、OEL-AD，每方法两根相邻柱，顺序为L2→Collision。',
 '- 同一方法同色系：L2为原深色，Collision为同色加白的浅色；图例和柱下L2/Col标签共同说明指标。',
 '- 左轴：Avg L2（m）；右轴：Avg Collision（%）；最外侧右轴：保留的Native Evo返回值。Native点放在各方法双柱中心，每类别内连接三个Boston模型。',
 '- 原32项Planning均值与CI、12项Native Evo数值均保持原值；没有重跑模型、改指标、重新筛选样本。原Evo统计范围及空匹配零返回的含义保持原[分组说明](summary.md)。',
 '- [新主图PDF](experiment1_planning_combined.pdf) / [PNG](experiment1_planning_combined.png) / [SVG](experiment1_planning_combined.svg)，已同步到../figures/experiment1_planning。',
 '- [数值标注版](experiment1_planning_combined_annotated.pdf)，已同步到../figures/experiment1_planning_annotated。',
 '- [统一Evo道路cohort版](experiment1_planning_combined_consistent_cohort.pdf)，该版Evo All沿用此前统一cohort值，未重新定义。',
 '- 旧双子图备份在previous_two_panel_figures/；[条形坐标与数值](combined_bar_plot_data.csv)、[点线坐标与数值](combined_native_point_data.csv)、[验证结果](combined_plot_validation.json)。',
 '- 复现：在项目根目录运行`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/native_evo_overlay/merge_planning_metrics.py`。','']))
 print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
