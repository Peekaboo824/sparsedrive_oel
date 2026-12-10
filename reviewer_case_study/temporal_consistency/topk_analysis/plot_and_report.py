#!/usr/bin/env python
"""Publication plots and candid report of all predefined Top-K outcomes."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT=Path(__file__).resolve().parent;METHODS=['zeroshot','planning_only','oel'];NAMES=['Zero-shot','Planning-only','OEL-AD'];COLORS=['#7D8792','#CC8C52','#388D83'];CATS=['All','Straight','Curved','Intersection'];KS=[1,5,10,20]
def read(n):return list(csv.DictReader(open(OUT/n)))
def f(x,d=3):return f'{float(x):.{d}f}' if x!='' else 'N/A'
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/(name+'.'+ext),dpi=350,facecolor='white',bbox_inches='tight')
 plt.close(fig)
def tidy(ax):
 ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(axis='y',color='#E1E4E7',lw=.6);ax.set_axisbelow(True);ax.tick_params(width=.7,length=3)
def bars(ax,rr,metric,ylabel):
 for j,(r,c) in enumerate(zip(rr,COLORS)):
  if r[metric]=='':ax.text(j,.05,'N/A',ha='center',transform=ax.get_xaxis_transform());continue
  value=float(r[metric]);lo=float(r[metric+'_ci_low']);hi=float(r[metric+'_ci_high']);ax.bar(j,value,.58,color=c,zorder=3);ax.errorbar(j,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],fmt='none',ecolor='#444950',elinewidth=.8,capsize=3,zorder=4)
 ax.set_xticks(range(3));ax.set_xticklabels(NAMES,fontsize=8);ax.set_ylabel(ylabel);ax.set_ylim(bottom=0);tidy(ax)

def main():
 summary=read('summary_by_protocol.csv');coverage=read('own_topk_availability.csv');paired=read('paired_comparisons.csv');conditional=read('training_style_summary.csv');protocol=json.loads((OUT/'protocol.json').read_text());done=json.loads((OUT/'analysis_complete.json').read_text());assert done['finished'];(OUT/'figures').mkdir(exist_ok=True)
 plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','DejaVu Serif'],'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
 def get(th,k,rule,cat,m):return next(r for r in summary if float(r['threshold'])==th and int(r['K'])==k and r['selection_rule']==rule and r['scenario']==cat and r['method']==m)
 fig,axs=plt.subplots(2,3,figsize=(10.3,6.0));fig.subplots_adjust(hspace=.55,wspace=.4,bottom=.16,top=.90)
 for ri,th in enumerate([.2,.05]):
  rr=[get(th,10,'union_topk','All',m) for m in METHODS];label='Primary score >= 0.20' if th==.2 else 'Low-confidence score >= 0.05'
  bars(axs[ri,0],rr,'consistency_L2_m','Consistency L2 (m)');bars(axs[ri,1],rr,'prediction_to_GT_m','Prediction-to-GT L2 (m)')
  axs[ri,0].set_title(label+'\nTop-10 union, same GT agents');axs[ri,1].set_title(f"N={rr[0]['n_agent_pairs']} agent pairs; {rr[0]['n_frame_pairs']} frame pairs")
  for j,(m,c) in enumerate(zip(METHODS,COLORS)):
   r=next(r for r in coverage if float(r['threshold'])==th and int(r['K'])==10 and r['scenario']=='All' and r['method']==m);v=float(r['own_topk_GT_pair_coverage_pct']);axs[ri,2].bar(j,v,.58,color=c,zorder=3);axs[ri,2].annotate(f"{v:.2f}%",(j,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
  axs[ri,2].set_xticks(range(3));axs[ri,2].set_xticklabels(NAMES,fontsize=8);axs[ri,2].set_ylabel('Own Top-10 GT pair coverage (%)');axs[ri,2].set_title('Own selections, before common-agent filter');axs[ri,2].set_ylim(bottom=0);tidy(axs[ri,2])
 fig.text(.08,.025,'Error bars: 95% scene-cluster bootstrap CI. Lower residual is better; missing matches are not zero.\nCoverage: selected queries associated with the same GT agent in both frames / (10 x 3,066 eligible pairs).',fontsize=8,color='#555B61');save(fig,'top10_consistency_and_coverage')
 fig,axs=plt.subplots(1,2,figsize=(8.5,3.4));fig.subplots_adjust(bottom=.22,wspace=.3,top=.85)
 for ax,th in zip(axs,[.2,.05]):
  for m,name,c in zip(METHODS,NAMES,COLORS):
   rr=[get(th,k,'union_topk','All',m) for k in KS];values=[float(r['consistency_L2_m']) if r['consistency_L2_m'] else np.nan for r in rr];ax.plot(KS,values,'o-',color=c,label=name,lw=1.4,ms=4)
  ax.set_xticks(KS);ax.set_xlabel('Attention Top-K');ax.set_ylabel('Same-agent consistency L2 (m)');ax.set_title('Score >= '+str(th));tidy(ax)
  rr=[get(th,k,'union_topk','All','oel') for k in KS];ax.text(.03,.98,'Agent pairs: '+', '.join(r['n_agent_pairs'] for r in rr),transform=ax.transAxes,va='top',fontsize=7.5)
 axs[0].legend(frameon=False,fontsize=8);fig.text(.08,.02,'K=10 is the fixed primary setting; K=1/5/20 are sensitivity checks. Different K values select different target sets.',fontsize=7.5);save(fig,'K_sensitivity_common_union')
 fig,axs=plt.subplots(2,2,figsize=(10.2,5.8));fig.subplots_adjust(hspace=.5,wspace=.25,bottom=.15,top=.89);x=np.arange(4);width=.22
 for ri,th in enumerate([.2,.05]):
  for ci,(metric,ylabel) in enumerate([('consistency_L2_m','Consistency L2 (m)'),('prediction_to_GT_m','Prediction-to-GT L2 (m)')]):
   ax=axs[ri,ci]
   for mi,(m,c) in enumerate(zip(METHODS,COLORS)):
    rr=[get(th,10,'union_topk',cat,m) for cat in CATS];v=np.array([float(r[metric]) if r[metric] else np.nan for r in rr]);ax.bar(x+(mi-1)*width,v,width*.9,color=c,zorder=3)
   counts=[get(th,10,'union_topk',cat,'oel')['n_agent_pairs'] for cat in CATS];ax.set_xticks(x);ax.set_xticklabels([cat+'\nN='+n for cat,n in zip(CATS,counts)],fontsize=8);ax.set_ylabel(ylabel);ax.set_title('Score >= '+str(th)+' | Attention Top-10 union');tidy(ax)
 fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(COLORS,NAMES)],loc='upper center',ncol=3,frameon=False);fig.text(.08,.02,'Same GT targets within each road group; empty groups are N/A, not zero. All is an aggregate.',fontsize=8);save(fig,'top10_by_road')
 # Conditional pseudo-matching: show coverage alongside the residual, never use it to rank methods.
 fig,axs=plt.subplots(1,2,figsize=(8,3.4));fig.subplots_adjust(bottom=.22,wspace=.35,top=.82)
 tr=[next(r for r in conditional if r['scenario']=='All' and int(r['K'])==10 and r['method']==m) for m in METHODS]
 for j,(r,c) in enumerate(zip(tr,COLORS)):
  if r['mean_frame_L1_m']:axs[0].bar(j,float(r['mean_frame_L1_m']),.55,color=c)
  else:axs[0].text(j,.05,'N/A',ha='center',transform=axs[0].get_xaxis_transform())
  axs[1].bar(j,float(r['used_fraction_all_selected_pct']),.55,color=c);axs[1].annotate('N='+r['used_agent_pairs'],(j,float(r['used_fraction_all_selected_pct'])),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
 for ax in axs:ax.set_xticks(range(3));ax.set_xticklabels(NAMES);tidy(ax);ax.set_ylim(bottom=0)
 axs[0].set_ylabel('Conditional mean-frame L1 (m)');axs[1].set_ylabel('Used / nominal Top-10 queries (%)');fig.suptitle('Training-style diagnostic: continuous eval, not exact Evo loss replay',fontsize=10);fig.text(.08,.02,'Entropy > 0.2; next raw confidence > 0.4; nearest neighbor < 2 m. Targets differ; not a fair ranking.',fontsize=8);save(fig,'conditional_pseudo_matching')
 primaryrows=[];verdict=[]
 for th in [.2,.05]:
  rr=[get(th,10,'union_topk','All',m) for m in METHODS]
  for r in rr:primaryrows.append([th,NAMES[METHODS.index(r['method'])],r['n_agent_pairs'],r['n_frame_pairs'],f(r['consistency_L2_m']),f(r['consistency_L1_m']),f(r['prediction_to_GT_m']),f(r['next_detection_to_GT_m'])])
  available=[r for r in rr if r['consistency_L2_m']!=''];winner=min(available,key=lambda r:float(r['consistency_L2_m']))['method'] if len(available)==3 else None
  verdict.append(f"- score≥{th}：固定K=10、共同GT目标Top-K并集上，最低平均一致性误差为 **{NAMES[METHODS.index(winner)] if winner else '无法排名（有效样本不足）'}**。"+('OEL-AD在此协议下最好。' if winner=='oel' else '该结果不支持OEL-AD在此协议下时序一致性最好。'))
 own=[]
 for th in [.2,.05]:
  for m in METHODS:
   r=get(th,10,'own_topk','All',m);av=next(x for x in coverage if float(x['threshold'])==th and int(x['K'])==10 and x['method']==m and x['scenario']=='All');own.append([th,NAMES[METHODS.index(m)],r['n_agent_pairs'],f(r['consistency_L2_m']),av['own_topk_with_both_frame_GT_matches'],f(av['own_topk_GT_pair_coverage_pct'],2)])
 text='\n'.join(['# Attention Top-K 时序一致性：真实检查点重推理','',
 '**本实验按训练配置固定K=10，检验OEL-AD在规划关注Agent上的跨帧几何一致性是否改善。K=1/5/20为预设敏感性分析，K、匹配阈值和目标规则在OEL新推理结果产生前固定。**','',
 *verdict,'',
 '## 样本与实现','',
 '- 三个真实检查点各重新推理Boston全部3,727帧、94个scene，共11,181个模型-帧。沿用原可靠sample token及完整ego GT资格，得到3,066个相邻帧对。原results.pkl、CSV与模型权重均未修改，新结果独立保存。',
 '- 使用同一份已保存OEL架构及测试pipeline加载三个检查点，strict=True；原生FP16、eval模式、不更新参数。相同batch size=8、相同scene分组、独立slot按时间顺序推理，组间显式清空时序缓存。为减少跨模型设置混杂，Attention诊断不经过Planning collision rescore；该后处理也不会反馈改变Attention。',
 '- 当前MotionPlanningHead先按检测原始类别置信度取50个Query，再取最后一个gnn层的Ego→Agent Attention。分别调用原生torch.topk提取K=1/5/10/20，K=10为主协议；不是按距离Top-K，也不是直接按检测置信度取10个。保存全部900个Query的位置、预测首点、标签和置信度，以及Attention池与精确Top-K Query索引。',
 '- 保存结果原先不含Attention，不能把现有CSV的几何最近Agent冒充训练Top-K。本次Attention与Motion/Detection来自同一次新前向，未混用历史Query索引。下一帧为连续eval推理，不是训练时临时复制head生成的分支。',
 '- 首批数据已与原dataset输入逐项相等核对，并与原生Detection和Motion decoder按Query映射核对框、质量调整分数、类别与最高分Motion模式首点。逐帧GT身份、几何残差及完整性另见验证结果。FP16推理具有数值敏感性，本批结果作为新实验，不声称与历史results.pkl逐位一致。','',
 '## 指标与公平目标集合','',
 '1. 相邻帧同scene、0.4<dt<0.6s。GT需有LiDAR点并处于nuScenes类别距离范围，排除barrier/traffic cone，首个未来点有效。使用质量调整分数≥0.2（主协议）和≥0.05（低置信度诊断）分别做同类别、置信度降序、中心距离严格<2m的一对一GT关联。通过相同GT instance身份跨帧、跨模型对应。',
 '2. **主比较：Top-K并集∩共同GT目标。** 在三模型两帧都匹配成功的GT集合内，保留至少被一个模型选入Top-K的目标；三个模型评价同一批GT Agent。未要求同一Query索引，也没有事后挑“OEL更一致”的Agent。',
 '3. **固定源模型Top-K**与**三模型Top-K交集**作为预设补充，仍在相同共同GT身份上比较；**各自Top-K**因目标集合不同，只作描述，不能凭均值宣称模型更优。All-common控制报告不加Attention筛选的新推理基准。',
 '4. 每Agent取最高Motion Score模式的第一个未来点；在当前LiDAR平面位置补z=0，用真实LiDAR→Global→下一帧LiDAR变换，再与对应下一帧检测中心计算L2及逐坐标mean L1。同时报告预测点→下一帧人工GT、下一帧检测→人工GT，防止两个错误估计互相一致。',
 '5. 主均值按Agent-帧对加权；补充表先逐帧平均再对帧等权。95%CI按scene聚类bootstrap1,000次、seed=0。未匹配目标计入覆盖率损失，不填零误差。样本对不是独立Agent总数，CSV另列独立GT身份数量。','',
 '## 固定K=10主结果','',table(['分数阈值','方法','共同Agent样本对','帧对','一致性L2(m)','一致性L1(m)','Prediction→GT(m)','Next detection→GT(m)'],primaryrows),'',
 '该表的三个模型在每个阈值内使用完全相同目标。不同阈值改变有效目标集合，不能将两行阈值之间的差值解释为模型改善。本次Top-K分析仍未获得OEL-AD整体几何一致性改善的证据。','',
 '## 各自Top-10与匹配覆盖率','',table(['阈值','方法','共同集合内自选样本对','自选一致性L2(m)','本模型Top-10有效GT样本对','本模型Top-10 GT覆盖率%'],own),'',
 '自选均值的Agent集合可能不同；本模型有效GT样本对数量在要求其他模型也匹配之前统计。覆盖率分母为10×3,066，不是GT Recall。共同目标筛选仍有条件选择偏差，不能代表未检测Agent的全体一致性。','',
 '## 训练式伪匹配诊断','',
 table(['方法','熵门控帧对','下一帧高分目标可用帧','使用的Agent样本对','占名义Top-10比例%','条件逐帧L1(m)'],[[NAMES[j],r['entropy_gate_frame_pairs'],r['next_raw_conf_gt0p4_available_frames'],r['used_agent_pairs'],f(r['used_fraction_all_selected_pct'],2),f(r['mean_frame_L1_m'])] for j,r in enumerate(tr)]),'',
 '此诊断使用训练配置的entropy>0.2、下一帧原始分类置信度>0.4、距离<2m的最近邻伪匹配，允许重复伪目标。它使用连续eval下一帧，未复现训练临时head分支，因此不是精确Evo loss。残差本身被<2m门控截断、三个方法目标集合不同；低均值伴随极低覆盖或无匹配不能当作一致性最好。无匹配记N/A，绝不把原生空损失的零张量当成零误差。','',
 '## 图、数据与复现','',
 '- [固定Top-10一致性、人工GT误差与覆盖率](figures/top10_consistency_and_coverage.pdf) / [PNG](figures/top10_consistency_and_coverage.png)。',
 '- [完整K敏感性](figures/K_sensitivity_common_union.pdf)；[四类道路Top-10结果](figures/top10_by_road.pdf)；[伪匹配条件误差与覆盖](figures/conditional_pseudo_matching.pdf)。',
 '- [全部协议均值和CI](summary_by_protocol.csv)、[逐帧等权补充](frame_weighted_summary.csv)、[同Agent配对增益与胜率](paired_comparisons.csv)、[自选Top-K可用性](own_topk_availability.csv)。',
 '- [共同GT Agent逐项数据](common_agent_metrics.csv)、[逐帧覆盖](frame_coverage.csv)、[伪匹配逐帧指标](training_style_frame_metrics.csv)、[伪匹配汇总](training_style_summary.csv)。',
 '- [预设协议和输入SHA256](protocol.json)、[验证结果](validation_results.json)。原始Attention/Query/首点结果在`inference/{method}/{scene_token}.npz`，所有新代码均在本目录。',
 '- 可复现执行：`bash reviewer_case_study/temporal_consistency/topk_analysis/run.sh`。已有完整scene在签名核对后复用。仅重汇总/绘图：运行本目录`summarize_topk.py`、`plot_and_report.py`、`validate_topk.py`。',''])
 (OUT/'summary.md').write_text(text);print('\n'.join(verdict));print('TOP-K PLOTS AND REPORT COMPLETE')
if __name__=='__main__':main()
