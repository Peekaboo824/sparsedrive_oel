#!/usr/bin/env python
"""Road-stratified native Evo returns and planning bar/line comparison.
All original raw batch returns are retained verbatim. Road returns reapply the
native nonempty-frame mean/empty-zero reduction to the labelled road subset
inside each original batch, before averaging batches containing that road.
"""
import csv,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent;CASE=SCENARIO.parent;INTERNAL=CASE/'temporal_consistency/model_internal_consistency'
sys.path.insert(0,str(SCENARIO/'source_domain_evaluation'))
from plot_source_comparison import brace
CATS=['All','Straight','Curved','Intersection'];MODELS=['zeroshot','planning_only','oel'];METHODS=['source']+MODELS;NAMES=['Source reference*','Zero-shot','Planning-only','OEL-AD'];COLORS=['#A4ABB2','#CE7956','#6B8DAF','#3C9386']

def read(p):return list(csv.DictReader(open(p)))
def write(p,rows):
 with open(p,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def aggregate():
 plan=json.loads((INTERNAL/'protocol.json').read_text());labels={r['sample_token']:r for r in read(SCENARIO/'scenario_labels.csv')};assert len(labels)==3159
 planning=read(SCENARIO/'source_domain_evaluation/combined_domain_planning.csv');reported=read(INTERNAL/'summary_by_protocol.csv');rows=[];batches=[];frames=[];paths=[INTERNAL/'protocol.json',INTERNAL/'summary_by_protocol.csv',SCENARIO/'scenario_labels.csv',SCENARIO/'source_domain_evaluation/combined_domain_planning.csv']
 for method in MODELS:
  returns={cat:[] for cat in CATS};consistent=[];real_slots=[];nsample={cat:0 for cat in CATS};nactive={cat:0 for cat in CATS};nqueries={cat:0 for cat in CATS};batch_rows=[];seen=[]
  for worker in [0,1]:
   cp=INTERNAL/('native_checks_'+method+'_worker'+str(worker)+'.json');paths.append(cp);checks=json.loads(cp.read_text());scenes=plan['worker_scenes'][worker];ci=0
   for groupno,start in enumerate(range(0,len(scenes),8)):
    group=scenes[start:start+8];data={}
    for scene in group:
     p=INTERNAL/'native_inference'/method/(scene+'.npz');paths.append(p);z=dict(np.load(p));assert z['sample_tokens'].tolist()==[str(t) for t in z['sample_tokens']];data[scene]=z
    lengths={s:len(data[s]['sample_tokens']) for s in group}
    for step in range(max(lengths.values())):
     check=checks[ci];ci+=1;assert check['native_call']==ci and check['batch_size']==len(group);assert np.isclose(check['native_loss'],check['recomputed_loss'],atol=1e-6)
     actual=[]
     for slot,s in enumerate(group):
      if step>=lengths[s]:continue
      z=data[s];token=str(z['sample_tokens'][step]);used=int(z['n_used'][step]);l1=float(z['frame_L1_m'][step]);assert (used>0)==np.isfinite(l1);seen.append(token)
      row={'method':method,'worker':worker,'batch_id':ci,'group':groupno,'group_step':step,'slot':slot,'sample_token':token,'scene_token':s,'scenario':labels[token]['scenario'] if token in labels else 'outside_original_road_cohort','in_original_planning_cohort':token in labels,'n_used_queries':used,'active':used>0,'conditional_frame_L1_m':l1 if used else '', 'empty_zero_frame_value':l1 if used else 0.,'original_native_batch_return':float(check['native_loss'])};actual.append(row);frames.append(row)
     original=float(check['native_loss']);returns['All'].append(original)
     full_active=[r['conditional_frame_L1_m'] for r in actual if r['active']];real_slots.append(float(np.mean(full_active)) if full_active else 0.)
     original_row={'method':method,'worker':worker,'batch_id':ci,'scenario':'All','scope':'legacy_native_audit','scheduled_slots':len(group),'actual_slots':len(actual),'selected_slots':len(group),'active_slots':int(check['successful_frame_calls']),'used_queries':'','return_value':original,'empty_return':int(check['successful_frame_calls'])==0,'includes_boundary_padding':len(actual)<len(group)};batch_rows.append(original_row)
     selected=[r for r in actual if r['in_original_planning_cohort']]
     if selected:
      active=[r['conditional_frame_L1_m'] for r in selected if r['active']];v=float(np.mean(active)) if active else 0.;consistent.append(v);batch_rows.append({'method':method,'worker':worker,'batch_id':ci,'scenario':'All','scope':'planning_cohort_reduced','scheduled_slots':len(group),'actual_slots':len(actual),'selected_slots':len(selected),'active_slots':len(active),'used_queries':sum(r['n_used_queries'] for r in selected),'return_value':v,'empty_return':not active,'includes_boundary_padding':False})
     for cat in CATS[1:]:
      selected=[r for r in actual if r['scenario']==cat]
      if not selected:continue
      active=[r['conditional_frame_L1_m'] for r in selected if r['active']];v=float(np.mean(active)) if active else 0.;returns[cat].append(v);nsample[cat]+=len(selected);nactive[cat]+=len(active);nqueries[cat]+=sum(r['n_used_queries'] for r in selected);batch_rows.append({'method':method,'worker':worker,'batch_id':ci,'scenario':cat,'scope':'planning_cohort_reduced','scheduled_slots':len(group),'actual_slots':len(actual),'selected_slots':len(selected),'active_slots':len(active),'used_queries':sum(r['n_used_queries'] for r in selected),'return_value':v,'empty_return':not active,'includes_boundary_padding':False})
   assert ci==len(checks)
  assert len(seen)==len(set(seen))==3727;assert sum(nsample[c] for c in CATS[1:])==3159
  reference=next(r for r in reported if r['protocol']=='native' and r['scope']=='all_eligible' and r['method']==method);assert len(returns['All'])==int(reference['native_call_count'])==480;assert abs(np.mean(returns['All'])-float(reference['mean_native_batch_return_including_empty']))<1e-12
  for cat in CATS:
   subset=[b for b in batch_rows if b['scenario']==cat and b['scope']==('legacy_native_audit' if cat=='All' else 'planning_cohort_reduced')];rows.append({'scenario':cat,'method':method,'scope':'legacy_native_audit' if cat=='All' else 'planning_cohort_reduced','native_return_mean':float(np.mean(returns[cat])),'n_batches':len(subset),'n_empty_batches':sum(b['empty_return'] for b in subset),'empty_batch_pct':100*sum(b['empty_return'] for b in subset)/len(subset),'n_actual_road_frames':3727 if cat=='All' else nsample[cat],'n_active_road_frames':'' if cat=='All' else nactive[cat],'n_used_road_queries':'' if cat=='All' else nqueries[cat],'All_planning_cohort_mean':float(np.mean(consistent)),'All_planning_cohort_batches':len(consistent),'All_real_slots_mean_no_padding':float(np.mean(real_slots)),'raw_padding_slots':sum(b['scheduled_slots']-b['actual_slots'] for b in subset) if cat=='All' else 0})
  batches+=batch_rows
 write(OUT/'native_evo_by_road.csv',rows);write(OUT/'batch_road_reductions.csv',batches);write(OUT/'frame_road_membership.csv',frames)
 (OUT/'input_manifest.json').write_text(json.dumps({str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,'sha256':sha(p)} for p in dict.fromkeys(paths)},indent=2))
 return rows,planning,batches,labels

def save(fig,stem):
 for ext in ['png','pdf','svg']:fig.savefig(str(stem)+'.'+ext,dpi=400,facecolor='white')
 plt.close(fig)

def draw(evo,planning,coherent=False,annotated=False):
 plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','DejaVu Serif'],'font.size':10,'axes.labelsize':10.5,'axes.titlesize':11,'xtick.labelsize':10,'ytick.labelsize':9,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
 lookup={(r['scenario'],r['setting']):r for r in planning};elook={(r['scenario'],r['method']):r for r in evo}
 fig,axs=plt.subplots(1,2,figsize=(14.,6.0));fig.subplots_adjust(left=.060,right=.94,bottom=.32,top=.82,wspace=.39);x=np.arange(4);width=.165;offsets=(np.arange(4)-1.5)*width
 right=[];point_records=[]
 maxe=max(float(r['native_return_mean']) for r in evo);native_top=max(.8,maxe*1.18)
 for ai,(ax,metric,ylabel) in enumerate(zip(axs,['Avg_L2_m','Avg_Collision_pct'],['Average planning L2 (m)','Average collision rate (%)'])):
  top=0
  for mi,(method,color) in enumerate(zip(METHODS,COLORS)):
   rr=[lookup[(cat,method)] for cat in CATS];values=np.array([float(r[metric]) for r in rr]);lo=np.array([float(r[metric+'_ci_low']) for r in rr]);hi=np.array([float(r[metric+'_ci_high']) for r in rr]);top=max(top,float(hi.max()));xx=x+offsets[mi]
   ax.bar(xx,values,width*.89,color=color,edgecolor='white',linewidth=.6,hatch='///' if method=='source' else None,zorder=3);ax.errorbar(xx,values,yerr=[np.maximum(values-lo,0),np.maximum(hi-values,0)],fmt='none',ecolor='#42474C',elinewidth=.7,capsize=2,capthick=.7,zorder=4)
   if annotated:
    for xc,v,h in zip(xx,values,hi):ax.annotate(f'{v:.2f}',(xc,h),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=8,color='#41464B')
  ax.set_xlim(-.58,3.58);ax.set_ylim(0,max(.05,top*1.18));ax.set_ylabel(ylabel,labelpad=7);ax.set_title('(a) Planning accuracy' if ai==0 else '(b) Collision rate',loc='left',fontweight='semibold',pad=14);ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.set_xticks(x);ax.set_xticklabels(CATS);ax.tick_params(axis='x',length=0,pad=50);ax.set_axisbelow(True);ax.grid(axis='y',color='#DEE2E6',lw=.6)
  for side in ['top','right']:ax.spines[side].set_visible(False)
  for side in ['left','bottom']:ax.spines[side].set_color('#777C82')
  for xx in x:
   brace(ax,xx+offsets[0]-width*.43,xx+offsets[0]+width*.43,-.045,'SG*');brace(ax,xx+offsets[1]-width*.43,xx+offsets[3]+width*.43,-.045,'Boston')
  lineax=ax.twinx();right.append(lineax);lineax.set_zorder(ax.get_zorder()+1);lineax.patch.set_visible(False);lineax.set_ylim(0,native_top);lineax.set_ylabel('Native Evo return (right axis)\nincluding empty-match zeros',fontsize=9,labelpad=8);lineax.yaxis.set_major_locator(MaxNLocator(nbins=5));lineax.tick_params(axis='y',labelsize=8.5,color='#353A40');lineax.spines['top'].set_visible(False);lineax.spines['left'].set_visible(False);lineax.spines['bottom'].set_visible(False);lineax.spines['right'].set_color('#777C82')
  for ci,cat in enumerate(CATS):
   xx=x[ci]+offsets[1:];vals=[float(elook[(cat,m)]['All_planning_cohort_mean'] if coherent and cat=='All' else elook[(cat,m)]['native_return_mean']) for m in MODELS]
   lineax.plot(xx,vals,'o--',color='#20242A',lw=1.15,markersize=5.3,markerfacecolor='white',markeredgewidth=1.2,zorder=8,clip_on=False)
   for j,(xc,v,m) in enumerate(zip(xx,vals,MODELS)):
    # Labels explicitly say E= to distinguish them from bar-metric annotations.
    lineax.annotate(f'E={v:.3f}',(xc,v),xytext=(0,10 if j!=1 else 9),textcoords='offset points',ha='center',va='bottom',fontsize=7.3,color='#151A20',bbox={'boxstyle':'round,pad=.17','fc':'white','ec':'none','alpha':.88},zorder=9)
    point_records.append({'panel':ai,'scenario':cat,'method':m,'x_position':float(xc),'native_return':v,'reference_bar_x_position':float(x[ci]+offsets[METHODS.index(m)])})
 handles=[Patch(facecolor=c,edgecolor='white',hatch='///' if m=='source' else None,label=n) for c,m,n in zip(COLORS,METHODS,NAMES)]+[Line2D([],[],color='#20242A',ls='--',marker='o',markerfacecolor='white',label='Native Evo return (right axis)')]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.98),ncol=5,frameon=False,fontsize=10,handlelength=1.65,columnspacing=1.7)
 notes=['* SG: Singapore source training-scene reference (not held-out). Boston: target validation.','Bars: project Avg planning metrics; 95% scene-bootstrap CI. Points: native Evo returns, not GT prediction errors.','Empty-match returns remain zero; a lower return alone does not establish better geometric consistency.']
 notes.append('All and road groups: native reduction on the same 3,159 road-labelled planning frames.' if coherent else 'All points: original 480-batch audit. Road points: native reduction within the road-labelled planning cohort.')
 fig.text(.060,.027,'\n'.join(notes),fontsize=8.2,color='#555A60',ha='left',va='bottom',linespacing=1.45)
 stem=OUT/(('experiment1_planning_with_native_evo_consistent_cohort' if coherent else 'experiment1_planning_with_native_evo')+('_annotated' if annotated else ''));save(fig,stem)
 return point_records,stem

def report(rows,batches,labels,coherent_points,legacy_points):
 lookup={(r['scenario'],r['method']):r for r in rows};tab=[]
 for cat in CATS:tab.append([cat]+[f"{lookup[(cat,m)]['native_return_mean']:.6f}" for m in MODELS]+[lookup[(cat,'oel')]['n_batches']])
 consistent=[[m,f"{lookup[('All',m)]['native_return_mean']:.9f}",f"{lookup[('All',m)]['All_planning_cohort_mean']:.9f}",lookup[('All',m)]['All_planning_cohort_batches']] for m in MODELS]
 text='\n'.join(['# Planning柱形图叠加分道路Native Evo返回值','',
 '按用户指定保留原始All值0.286、0.638、0.071，并在All、Straight、Curved、Intersection的Boston三模型柱子横坐标上，叠加黑色圆点与虚线。左右轴分别为原Planning指标与Native Evo返回值；Singapore训练参考没有Evo结果，不补零或虚构点。','',
 '## 实际结果','',table(['道路形式','Zero-shot','Planning-only','OEL-AD','参与该组均值的batch数'],tab),'',
 '## 分组与归约协议','',
 '- 使用scenario_experiments/scenario_labels.csv中原Planning图相同的3,159个sample token道路标签：Straight 1,410、Curved 234、Intersection 1,515。按sample token关联原生重放保存的逐帧输出，不使用数组位置匹配，也不使用Agent感知/预测GT重新计算残差。道路标签本身仍采用既有ego路径与地图定义。',
 '- 原0.286/0.638/0.071是每模型480次get_evo_loss batch返回值的均值，包含空分支零返回以及scene末帧/padding槽位。All点直接使用保存的原生返回，未重新缩放。',
 '- 原batch会混合多个scene和道路类别。对每个道路类别，在每个原batch中仅取该类实际、已有道路标签的帧；若有成功匹配帧，对这些帧原生mean-coordinate L1取均值；若该类帧存在但全无匹配，则按原生规则返回0；若该batch没有该类帧，则不进入该类的batch均值。随后对含该类的batch等权平均。',
 '- 子组剔除非该组帧后重做原生归约，不把整个混合batch的loss贴到该类别，也不将原batch值重复分配给所有帧。场景末尾没有原Planning道路标签的帧和padding不纳入子组。',
 '- 因此：**All保留历史原生audit范围，而道路子组使用原Planning道路标签范围，二者不是完全相同cohort；各道路组还可能共享原batch。** 所以不能将三类均值按帧数简单加权并要求等于历史All。这是对用户指定原始All值的保留，并非声称它们是一个可加的逐帧指标。图下注释和CSV均标明这一点。',
 '- 另提供统一cohort图：All也限定原Planning的3,159帧，并采用同一“先batch内非空帧均值/全空零，再batch均值”的规则。其All值会变化，见下表；该版更适合要求All与子组样本范围一致的正文。batch归约仍非线性，子类均值也不要求按帧数加权回All。','',
 table(['方法','历史All（主图保留）','统一道路cohort的All（补充图）','统一cohort的batch数'],consistent),'',
 '## 零返回的解释','',
 '本图绘制的是用户指定的“包含空分支的原生返回均值”，不是仅成功匹配目标的几何残差。尤其Curved的OEL-AD返回0来自该组无有效匹配，不是物体位置预测完美一致。每组空batch比例、有效帧/Query数均保存于native_evo_by_road.csv。不要仅凭点线降低，推断内部协调改善或Planning收益的因果机制。','',
 '## 输出与复现','',
 '- [保留历史All的主图PDF](experiment1_planning_with_native_evo.pdf) / [PNG](experiment1_planning_with_native_evo.png) / [SVG](experiment1_planning_with_native_evo.svg)。此图已同步到../figures/experiment1_planning和experiment1_planning_annotated。',
 '- [统一cohort对照图PDF](experiment1_planning_with_native_evo_consistent_cohort.pdf) / [PNG](experiment1_planning_with_native_evo_consistent_cohort.png)。',
 '- [分组数值与样本数](native_evo_by_road.csv)、[逐batch子组归约](batch_road_reductions.csv)、[逐帧道路归属](frame_road_membership.csv)、[点柱横坐标核验](plot_points.csv)、[输入manifest](input_manifest.json)、[验证](validation_results.json)。',
 '- 绘图前旧版本保存在previous_figures/，原始模型、原生代码、实验pkl、道路标签与Planning/Evo逐帧指标均未修改。',
 '- 复现：在项目根目录运行`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/native_evo_overlay/build_overlay.py`。',''])
 (OUT/'summary.md').write_text(text)


def main():
 backup=OUT/'previous_figures';backup.mkdir(exist_ok=True)
 for stem in ['experiment1_planning','experiment1_planning_annotated']:
  for ext in ['png','pdf','svg']:
   p=SCENARIO/'figures'/(stem+'.'+ext);target=backup/p.name
   if p.exists() and not target.exists():shutil.copy2(p,target)
 rows,planning,batches,labels=aggregate();points,stem=draw(rows,planning,False);other,alt=draw(rows,planning,True);annotated_points,annotated_stem=draw(rows,planning,False,True);write(OUT/'plot_points.csv',[dict(scope='legacy_All',**r) for r in points]+[dict(scope='consistent_cohort',**r) for r in other]);report(rows,batches,labels,other,points)
 for output in ['experiment1_planning','experiment1_planning_annotated']:
  for ext in ['png','pdf','svg']:shutil.copy2(str(annotated_stem if output.endswith('_annotated') else stem)+'.'+ext,SCENARIO/'figures'/(output+'.'+ext))
 # Relevant data and numeric plotting checks, all without rerunning models.
 assert len(points)==24 and len(other)==24
 for r in points+other:assert r['method']!='source' and r['x_position']==r['reference_bar_x_position']
 for p,record in json.loads((OUT/'input_manifest.json').read_text()).items():
  q=Path(p);assert q.stat().st_size==record['bytes'] and q.stat().st_mtime_ns==record['mtime_ns'] and sha(q)==record['sha256']
 from PIL import Image
 for s in [stem,alt,annotated_stem]:
  with Image.open(str(s)+'.png') as im:im.verify()
  assert Path(str(s)+'.pdf').read_bytes().startswith(b'%PDF')
 for cat in CATS[1:]:
  target_n=sum(r['scenario']==cat for r in labels.values())
  for m in MODELS:assert next(r['n_actual_road_frames'] for r in rows if r['scenario']==cat and r['method']==m)==target_n
 result={'status':'passed','legacy_All_exactly_preserved':True,'original_native_batches_per_method':480,'road_labels_matched_by_sample_token':3159,'road_counts':{c:sum(r['scenario']==c for r in labels.values()) for c in CATS[1:]},'all_three_models_have_same_category_frame_counts':True,'native_category_reduction_recomputed_inside_original_batches':True,'legacy_All_and_road_subgroups_have_different_scopes_disclosed':True,'coherent_All_alternative_saved':True,'points_aligned_to_Boston_model_bar_x_positions':True,'no_Singapore_native_return_fabricated':True,'input_data_SHA256_unchanged':True,'empty_returns_retained_and_documented':True}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(table(['scenario','method','native return','batches','active frames','matched queries'],[[r['scenario'],r['method'],f"{r['native_return_mean']:.9f}",r['n_batches'],r['n_active_road_frames'],r['n_used_road_queries']] for r in rows]));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
