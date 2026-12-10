#!/usr/bin/env python
"""Internal coordination metrics: every geometric target is a model detection."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent;METHODS=['zeroshot','planning_only','oel'];NAMES=['Zero-shot','Planning-only','OEL-AD'];COLORS=['#7C8793','#CE8C52','#348C82'];LABELS={'continuous':'Continuous next-frame detection','native':'Native get_evo_loss replay (eval)'}
def read(n):return list(csv.DictReader(open(OUT/n)))
def f(x,d=3):return f'{float(x):.{d}f}' if x!='' else 'N/A'
def table(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def tidy(ax):
 ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(axis='y',color='#E0E3E7',lw=.55);ax.set_axisbelow(True);ax.set_xticks(range(3));ax.set_xticklabels(NAMES,fontsize=8);ax.set_ylim(bottom=0)
def save(fig,stem):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/(stem+'.'+ext),dpi=350,bbox_inches='tight',facecolor='white')
 plt.close(fig)

def main():
 rows=read('summary_by_protocol.csv');plan=json.loads((OUT/'protocol.json').read_text());paired=read('paired_common_active_frames.csv');(OUT/'figures').mkdir(exist_ok=True)
 def get(protocol,scope,m):return next(r for r in rows if r['protocol']==protocol and r['scope']==scope and r['method']==m)
 plt.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','DejaVu Serif'],'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,axs=plt.subplots(2,3,figsize=(10.8,6.2));fig.subplots_adjust(top=.88,bottom=.17,hspace=.48,wspace=.45)
 for ri,protocol in enumerate(['native','continuous']):
  rr=[get(protocol,'all_eligible',m) for m in METHODS]
  for j,(r,c) in enumerate(zip(rr,COLORS)):
   for ci,metric in [(0,'mean_frame_L1_m'),(1,'mean_frame_L2_m')]:
    if r[metric]=='':axs[ri,ci].text(j,.05,'N/A',transform=axs[ri,ci].get_xaxis_transform(),ha='center');continue
    v=float(r[metric]);lo=float(r[metric+'_ci_low']);hi=float(r[metric+'_ci_high']);axs[ri,ci].bar(j,v,.57,color=c,zorder=3);axs[ri,ci].errorbar(j,v,yerr=[[max(v-lo,0)],[max(hi-v,0)]],fmt='none',ecolor='#444A50',elinewidth=.8,capsize=3,zorder=4)
   v=float(r['query_match_pct_all']);axs[ri,2].bar(j,v,.57,color=c,zorder=3);axs[ri,2].annotate(f"{v:.2f}%\nN={r['used_query_pairs']}",(j,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=7.5)
  for ax in axs[ri]:tidy(ax)
  axs[ri,2].set_ylim(0,max(1.,max(float(r['query_match_pct_all']) for r in rr)*1.25))
  axs[ri,0].set_title(LABELS[protocol]+'\nConditional nonempty-frame residual');axs[ri,1].set_title('No perception / prediction GT');axs[ri,2].set_title('Matched / nominal Top-10 queries')
  axs[ri,0].set_ylabel('Mean coordinate L1 (m)');axs[ri,1].set_ylabel('Mean L2 distance (m)');axs[ri,2].set_ylabel('Query match coverage (%)')
 fig.text(.07,.035,f"K=10; entropy > 0.2; next raw detection confidence > 0.4; nearest distance < 2 m.\n{plan['eligible_frame_pairs']:,} eligible adjacent frame pairs per model. Error bars: 95% scene bootstrap CI. Empty matches are N/A.",fontsize=8,color='#555B61');save(fig,'internal_consistency_and_coverage')
 fig,axs=plt.subplots(1,2,figsize=(8.3,3.5));fig.subplots_adjust(wspace=.35,bottom=.26,top=.78)
 for ax,protocol in zip(axs,['native','continuous']):
  rr=[get(protocol,'common_active_frames',m) for m in METHODS]
  for j,(r,c) in enumerate(zip(rr,COLORS)):
   if r['mean_frame_L1_m']!='':ax.bar(j,float(r['mean_frame_L1_m']),.57,color=c)
   else:ax.text(j,.05,'N/A',ha='center',transform=ax.get_xaxis_transform())
  tidy(ax);ax.set_ylabel('Conditional mean L1 (m)');ax.set_title(LABELS[protocol]+f"\nCommon active frames N={rr[0]['active_frame_pairs']}")
 fig.text(.07,.035,'Same frames where every model has a valid native-rule match; each model uses its own Top-10 and detections.\nNo GT object identity, class matching, or GT future trajectory is used.',fontsize=8,color='#555B61');save(fig,'common_active_frames')
 fig,axs=plt.subplots(1,2,figsize=(8.1,3.6));fig.subplots_adjust(bottom=.24,wspace=.35,top=.8);rr=[get('native','all_eligible',m) for m in METHODS]
 for j,(r,c) in enumerate(zip(rr,COLORS)):axs[0].bar(j,float(r['mean_native_batch_return_including_empty']),.57,color=c);axs[1].bar(j,float(r['zero_native_call_pct']),.57,color=c)
 for ax in axs:tidy(ax)
 axs[0].set_ylabel('Mean native batch return');axs[1].set_ylabel('Empty native calls (%)');fig.suptitle('Native scalar-return audit: includes zero returns for no valid matches',fontsize=10);fig.text(.07,.03,'The native scalar is an implementation audit, not an unconditional geometric error.\nZero returns and padded scene-boundary slots are disclosed separately from valid-pair residuals.',fontsize=8,color='#555B61');save(fig,'native_scalar_and_empty_returns')
 own=[];shared=[];verdict=[]
 for protocol in ['native','continuous']:
  rr=[get(protocol,'all_eligible',m) for m in METHODS]
  for r in rr:own.append([LABELS[protocol],NAMES[METHODS.index(r['method'])],r['eligible_frame_pairs'],r['frames_with_next_confident_queries'],r['active_frame_pairs'],r['used_query_pairs'],f(r['query_match_pct_all'],2),f(r['mean_frame_L1_m']),f(r['mean_frame_L2_m'])])
  if all(r['mean_frame_L1_m']!='' for r in rr):winner=min(rr,key=lambda r:float(r['mean_frame_L1_m']))['method'];verdict.append(f"- **{LABELS[protocol]}**：非空帧条件L1最低为 **{NAMES[METHODS.index(winner)]}**。"+('OEL-AD在这个内部自洽性指标上均值最低。' if winner=='oel' else '此无Agent GT的口径仍未显示OEL-AD条件残差均值最低。'))
  else:verdict.append(f"- **{LABELS[protocol]}**：存在无有效匹配的方法，不能给出完整条件残差排名。")
  for m in METHODS:
   r=get(protocol,'common_active_frames',m);shared.append([LABELS[protocol],NAMES[METHODS.index(m)],r['active_frame_pairs'],r['used_query_pairs'],f(r['mean_frame_L1_m']),f(r['mean_frame_L2_m'])])
 checks=[]
 for m in METHODS:
  for worker in [0,1]:checks+=json.loads((OUT/('native_checks_'+m+'_worker'+str(worker)+'.json')).read_text())
 native_audit=[]
 for m in METHODS:
  r=get('native','all_eligible',m);native_audit.append([NAMES[METHODS.index(m)],r['native_call_count'],f(r['mean_native_batch_return_including_empty']),f(r['zero_native_call_pct'],2)])
 native_rows=[get('native','all_eligible',m) for m in METHODS]
 raw_best=min(native_rows,key=lambda r:float(r['mean_native_batch_return_including_empty']))
 raw_note=f"**原生函数含空分支的返回均值最低为{NAMES[METHODS.index(raw_best['method'])]}（{f(raw_best['mean_native_batch_return_including_empty'])}），该方法{f(raw_best['zero_native_call_pct'],2)}%的调用批次无有效匹配并返回零。原生返回值与非空匹配几何残差须分别解释。**"
 text='\n'.join(['# 模型内部时序一致性：不使用感知／预测 GT','',
 '**本实验直接检验当前Motion预测的下一帧Top-10位置，与下一帧Perception输出之间的模型内部自洽性。所有Agent选择、伪目标匹配和残差计算均不使用人工检测框、Agent未来轨迹、GT类别或GT身份。**','',
 raw_note,'',*verdict,'',
 '## 与上一版GT关联诊断的区别','',
 '上一版主要残差也以模型下一帧检测为目标，但借助GT确认跨帧/跨模型同一Agent，回答“同一批真实目标上的几何一致性”。本实验完全取消该身份筛选，按各模型自己的Attention Top-10和空间最近邻匹配，回答用户要求的“模型内部Motion/Perception是否协调”。GT关联误差与模型内部残差回答不同问题。','',
 '## 按实际训练代码定义','',
 '1. 当前Detection原始类别置信度预选50个Query，取最后gnn层Ego→Agent Attention的Top-10；从每个Query的最高Motion Score模式取首个未来增量，加当前检测中心得到下一时刻预测位置。',
 '2. 使用当前/下一帧的传感器位姿与标定，把预测位置补z=0后变换到下一帧LiDAR坐标系。位姿是坐标变换输入，不是Agent感知／预测GT。',
 '3. 下一帧所有900个检测Query中，取原始分类sigmoid最大值严格>0.4的预测中心作为伪目标，不使用质量调整分数、GT、类别一致性或GT身份。每个Top-10预测独立取最近伪目标，距离严格<2m才成功；允许多个预测匹配同一伪目标，与get_evo_loss一致。',
 '4. 原生Planning命令分支的六模态原始logits softmax熵严格>0.2才参与。仅保留原代码用于选择命令分支的导航命令gt_ego_fut_cmd，不将ego未来轨迹或Agent GT输入网络与匹配器。',
 '5. 对一个非空有效帧：L1 = mean(|dx|, |dy|)，即所有成功匹配Query的两个坐标一起求均值；L2另取欧式距离均值。主汇总先逐帧计算，再对非空帧等权平均，附scene-cluster bootstrap1,000次、seed=0的95%CI；另存按Query加权的均值。',
 f"6. 样本只依同scene、0.4<dt<0.6s确定，共 **{plan['eligible_frame_pairs']:,}个相邻帧对/模型**，不要求检测GT可用，也不要求Agent未来或Ego未来GT完整。输入覆盖Boston全部3,727帧、94个scene。每模型名义Top-10总数为{10*plan['eligible_frame_pairs']:,}个Query对。",'',
 '## 两种下一帧Detection分支','',
 '- **Native get_evo_loss replay（主实现核对）**：实际调用项目原生get_evo_loss。它deepcopy当前Head，将临时Head设为eval，用下一帧图像和对应投影/位姿前向，产生停止梯度的检测伪目标。当前模型冻结、eval、no-grad，不训练、不调用检测／预测GT loss，不更新BN；因此这是eval状态下对原生函数的重放，不声称复现训练模式的随机增强、Dropout、BN或优化过程。',
 '- **Continuous（部署诊断）**：取连续推理中真实下一帧的Detection输出，以完全相同的Top-10、原始分数阈值、距离门控和L1定义计算；没有任何GT身份匹配。复用已保存900-Query原始输出，并以sample token和时间戳对应。',
 '- **原代码时间戳行为保留**：get_evo_loss浅复制当前data，只替换下一帧img_metas/projection_mat/image_wh，并未替换顶层timestamp。因此原生临时Head收到的顶层timestamp仍为当前时刻，真实下一帧时间另存。此次不修改原代码，也不暗中修正这一行为；这也是原生临时分支与连续下一帧分支不同的原因之一。','',
 '## 完全无Agent GT的实际结果','',
 table(['协议','方法','相邻帧对','下一帧有高分伪目标的帧','有匹配帧','有效Query对','匹配比例%','条件帧均L1(m)','条件帧均L2(m)'],own),'',
 '匹配比例分母为K×全部有效相邻帧对；另存熵门控后的分母和有效场景数。上表每方法使用自己的Top-10，符合内部协调的定义；不同方法有效目标数差异通过覆盖率明确披露。空匹配为N/A，不作为零几何误差混入条件均值。','',
 '## 同一批共同非空帧上的比较','',
 table(['协议','方法','共同有效帧','有效Query对','条件帧均L1(m)','条件帧均L2(m)'],shared),'',
 '这个补充控制比较帧相同，每方法仍使用自己模型的Top-10和伪目标，不引入GT物体身份。配对改善量、CI及胜率见paired_common_active_frames.csv；模型输出相互一致本身不能替代独立的Planning准确性评价。','',
 '## 原生零返回与标量核对','',
 table(['方法','原生函数调用批次数','含空分支的原生返回均值','无有效匹配批次比例%'],native_audit),'',
 '原生get_evo_loss对一个完全无匹配的batch返回0×ref_tensor.sum()，用于维持计算图。该标量行为如实记录，但不能将无目标／无匹配的零返回解释为位置完全一致。此附表是原函数标量审计，包含末帧／padding槽位；它们不进入上述有效相邻帧对残差统计，也不将这个附表当成总体几何误差。','',
 '## 核验和可复现文件','',
 f"- 实际核对{len(checks)}次原生函数调用：独立逐样本重算结果与原生F.l1_loss(pred,target)参数及batch返回相等；临时Head与live Head不同、处于eval、伪目标无GT输入，首批检查live缓存未被临时分支修改。",
 '- PairFrame传入模型的数据采用白名单：图像、投影、尺寸、时间戳、传感器位姿和导航命令；GT框、GT标签、Agent未来轨迹／mask、instance GT身份均未传入。离线分析先将annotation裁成token、scene、timestamp和传感器位姿字段，不读取Agent GT字段。',
 '- [主图：内部残差与覆盖率](figures/internal_consistency_and_coverage.pdf) / [PNG](figures/internal_consistency_and_coverage.png)；[共同非空帧](figures/common_active_frames.pdf)；[原生零返回审计](figures/native_scalar_and_empty_returns.pdf)。',
 '- [全部均值、数量和CI](summary_by_protocol.csv)；[共同有效帧配对统计](paired_common_active_frames.csv)；[连续逐帧](continuous_frame_metrics.csv)／[逐Query](continuous_query_metrics.csv)；[原生逐帧](native_frame_metrics.csv)／[逐Query](native_query_metrics.csv)。',
 '- [原生batch返回及逐批核对](native_batch_returns.csv)、[协议](protocol.json)、[验证结果](validation_results.json)。原生捕获的Top-10位置和全部下一帧900个检测中心／分数保存在native_inference/{method}/{scene_token}.npz。',
 '- 所有新增代码与结果在本目录；原项目代码、配置、三个模型权重和旧结果未修改。重现：`bash reviewer_case_study/temporal_consistency/model_internal_consistency/run.sh`。',''])
 (OUT/'summary.md').write_text(text);print('\n'.join(verdict));print('MODEL-INTERNAL REPORT COMPLETE')
if __name__=='__main__':main()
