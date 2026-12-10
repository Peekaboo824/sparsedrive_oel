#!/usr/bin/env python
"""Read-only mechanism audit: saved real-batch Evo gradients + real plan modes.
The archived gradient batch is structural evidence, NOT a rerun of the paper
checkpoints or a causal explanation of their Boston performance.
"""
import ast,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));from analyze import load
METHODS=['zeroshot','planning_only','oel']

def savecsv(name,rows):
 with open(OUT/name,'w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def evoast(p):
 c=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SparseDrive')
 f=next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='get_evo_loss')
 return hashlib.sha256(ast.dump(f,include_attributes=False).encode()).hexdigest()
def gradient_audit():
 source=Path('/tmp/ctrv_v1_original_golden.pt');a=torch.load(source,map_location='cpu');g=a['grads']
 def norm(pred):
  vals=[v for k,v in g.items() if pred(k)];return {'recorded_gradient_tensors':len(vals),'nonzero_gradient_tensors':sum(bool(torch.count_nonzero(v)) for v in vals),'gradient_L2':float(sum(v.double().square().sum().item() for v in vals)**.5)}
 groups={'image_backbone':lambda k:k.startswith('img_backbone.'),'image_neck':lambda k:k.startswith('img_neck.'),'detection_head':lambda k:k.startswith('head.det_head.'),'ego_image_encoder':lambda k:'instance_queue.ego_feature_encoder.' in k,'shared_spatial_attention':lambda k:any(k.startswith('head.motion_plan_head.layers.%d.'%i) for i in [1,8,15]),'shared_temporal_attention':lambda k:any(k.startswith('head.motion_plan_head.layers.%d.'%i) for i in [0,7,14]),'shared_map_cross_attention':lambda k:any(k.startswith('head.motion_plan_head.layers.%d.'%i) for i in [3,10,17]),'motion_regression_output':lambda k:'motion_reg_branch.' in k,'motion_classification_output':lambda k:'motion_cls_branch.' in k,'planning_regression_output':lambda k:'plan_reg_branch.' in k,'planning_classification_output':lambda k:'plan_cls_branch.' in k,'planning_status_output':lambda k:'plan_status_branch.' in k}
 rows=[{'group':name,**norm(pred)} for name,pred in groups.items()];savecsv('archived_evo_gradient_groups.csv',rows)
 current=ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py';baseline=ROOT/'tests/ctrv_v1/baseline/sparsedrive.py.txt'
 result={'source':str(source),'source_bytes':source.stat().st_size,'source_sha256':filehash(source),'raw_evo':float(a['raw_evo']),'scope':'Existing original-labelled real-mini-batch diagnostic; NOT an experiment on the current paper checkpoints. No new forward/backward or training executed.','current_evo_AST':evoast(current),'baseline_evo_AST':evoast(baseline),'same_evo_function_AST':evoast(current)==evoast(baseline),'groups':rows}
 for name in ['shared_spatial_attention','shared_temporal_attention','shared_map_cross_attention','ego_image_encoder']:assert next(r for r in rows if r['group']==name)['nonzero_gradient_tensors']>0
 for name in ['planning_regression_output','planning_classification_output','planning_status_output']:assert next(r for r in rows if r['group']==name)['recorded_gradient_tensors']==0
 (OUT/'archived_evo_gradient_audit.json').write_text(json.dumps(result,indent=2));return result

def mode_audit():
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp']);by={i['token']:(j,i) for j,i in enumerate(infos)}
 cases=list(csv.DictReader(open(CASE/'temporal_consistency/display_cases.csv')));tokens=[r['sample_token'] for r in cases]
 rows=[];permode=[]
 for m in METHODS:
  data=load(CASE/'temporal_consistency/inputs'/(m+'_aligned_cpu.pkl'))
  for t in tokens:
   j,i=by[t];r=data[j]['img_bbox'];cmd=int(i['gt_ego_fut_cmd'].argmax());plans=r['planning'][cmd].numpy();gt=i['gt_ego_fut_trajs'].cumsum(0);e=np.linalg.norm(plans-gt[None],axis=-1).mean(-1);dist=np.linalg.norm(plans-r['final_planning'].numpy()[None],axis=(1,2));selected=int(dist.argmin());assert dist[selected]<1e-5
   scores=r['planning_score'][cmd].numpy();best=int(e.argmin());selected_error=float(e[selected]);oracle=float(e[best])
   row={'method':m,'sample_token':t,'selected_mode':selected,'selected_L2':selected_error,'oracle_mode':best,'oracle_L2':oracle,'selection_regret':selected_error-oracle,'zero_scored_modes':int((scores==0).sum()),'max_saved_raw_det_class_score':float(r['cls_scores'].max())};rows.append(row)
   for k in range(len(e)):permode.append({'method':m,'sample_token':t,'mode':k,'L2':float(e[k]),'post_rescore_sigmoid_score':float(scores[k]),'selected':k==selected,'oracle':k==best})
 savecsv('planning_mode_metrics.csv',rows);savecsv('all_planning_modes.csv',permode)
 gain=[]
 for t in tokens:
  p=next(r for r in rows if r['method']=='planning_only' and r['sample_token']==t);o=next(r for r in rows if r['method']=='oel' and r['sample_token']==t)
  total=p['selected_L2']-o['selected_L2'];best=p['oracle_L2']-o['oracle_L2'];regret=p['selection_regret']-o['selection_regret'];assert abs(total-best-regret)<1e-6
  gain.append({'sample_token':t,'selected_L2_gain':total,'oracle_candidate_L2_gain':best,'selection_regret_reduction':regret,'selection_regret_fraction_of_gain':regret/total if abs(total)>1e-8 else None})
 savecsv('planning_gain_decomposition.csv',gain)
 # Output-level interventions on a verified common fixed-anchor mode index.
 anchors=[]
 for sub in ['e2e_without_detection_and_prediction_gt','oel_tr2.0_boston_8_2']:
  ck=torch.load(ROOT/'work_dirs'/sub/'latest.pth',map_location='cpu');anchors.append(ck['state_dict']['head.motion_plan_head.plan_anchor'].clone());del ck
 equal=torch.equal(anchors[0],anchors[1]);assert equal
 (OUT/'anchor_mode_alignment.json').write_text(json.dumps({'fixed_plan_anchors_equal':equal,'shape':list(anchors[0].shape),'scope':'Only fixed anchor mode indices are aligned; hidden feature vectors are not swapped.'},indent=2))
 counter=[]
 for t in tokens:
  for candidate_model in ['planning_only','oel']:
   for selection_model in ['planning_only','oel']:
    sm=next(r for r in rows if r['sample_token']==t and r['method']==selection_model)['selected_mode']
    e=next(r['L2'] for r in permode if r['sample_token']==t and r['method']==candidate_model and r['mode']==sm)
    counter.append({'sample_token':t,'candidate_model':candidate_model,'mode_index_from_model':selection_model,'mode_index':sm,'L2':e,'observed_original_output':candidate_model==selection_model})
 savecsv('output_mode_interventions.csv',counter)
 return rows,gain,counter

def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
 OUT.mkdir(exist_ok=True);gr=gradient_audit();rows,gain,counter=mode_audit()
 text=['# Evo 到 Planning 的中间机制审计','',
 '本次未训练、未修改原始源码/权重/推理结果。工作包括代码计算图核查、读取已有真实mini-batch梯度记录，以及对论文案例真实规划候选的误差分解。没有声称已经测量论文检查点的内部特征变化或完成因果干预。','',
 '## 正确的训练与推理链条','',
 'Evo一致性残差不是推理时输入Planning的变量。训练时，硬Top-K选择ego注意到的Agent，下一帧检测作为停止梯度的伪参照，L1残差对当前检测位置与第一步运动位移反向传播。梯度更新共享图像/检测特征提取器、时空交互模块以及Motion回归分支；后续前向中这些更新可以改变Ego聚合消息、规划特征及模式打分。训练还包含Planning/Map监督，Planning输出层通过自己的监督继续学习。','',
 '```mermaid','flowchart LR','  A[训练时 Evo 一致性损失] --> B[当前检测位置与运动回归梯度]','  B --> C[共享视觉特征与时空交互参数更新]','  C --> D[后续前向的 Ego 聚合特征]','  D --> E[规划候选轨迹与模式打分]','  E --> F[碰撞重评分与模式选择]','  F --> G[最终规划轨迹]','```','',
 '注意力机制有两个不同角色：ego-to-agent权重用于硬Top-K选取辅助任务目标；共享注意力模块则参与可微的特征变换。Top-K索引、模式argmax、熵阈值门控和伪目标最近邻选择都是离散操作，Evo不会经这些索引直接优化返回的ego-to-agent attention热图。共享注意力参数仍可经被选Agent的Motion回归路径收到梯度。','',
 '消息聚合可写为 `m_ego = sum_j A_ego,j * V_j`（省略多头、投影与残差）。A变化与V变化均能改变m_ego；即便A完全不变，V变了也能影响规划。因此“attention更集中”不能单独解释规划变好。独立自车图像分支、时序记忆、地图交互和后处理也都是可行路径。','',
 '## 已有梯度记录能证明什么','',
 '读取 `/tmp/ctrv_v1_original_golden.pt` 的已存Evo单独反向梯度，不是此次新跑的论文检查点或特定案例。该记录的Evo函数与当前实现、baseline快照AST一致，未加权Evo=%.9f。它只佐证计算路径存在，不证明规划改善由该路径造成。'%gr['raw_evo'],'',
 table(['参数组','记录梯度张量数','非零张量数','梯度L2'],[[r['group'],r['recorded_gradient_tensors'],r['nonzero_gradient_tensors'],'%.6g'%r['gradient_L2']] for r in gr['groups']]),'',
 'Planning regression/classification/status独立输出层未记录Evo直接梯度，但共享模块与自车图像encoder有非零梯度。不能把“无直接Evo梯度”误解为联合训练后这些Planning层不变：共享输入改变后，其Planning监督梯度也会改变。不同参数组范数受维度/尺度影响，不能据此排序模块重要性。','',
 '## 真实案例：主要改善发生在哪个输出环节','',
 '对每种方法，在GT command对应的6个规划模式上分别计算3秒平均L2。oracle=min(mode L2)仅用于事后诊断，不能部署时按GT选模式。定义选择后悔值=最终L2-oracle L2，则第三组到OEL的总增益严格等于oracle候选增益+选择后悔值减少。此恒等分解是输出定位，不是因果归因；两组的候选轨迹本身也不同。','',
 table(['Sample token','方法','最终选中L2','6候选最佳L2','选择后悔值','零分模式数'],[[r['sample_token'],r['method'],'%.4f'%r['selected_L2'],'%.4f'%r['oracle_L2'],'%.4f'%r['selection_regret'],r['zero_scored_modes']] for r in rows]),'',
 table(['Sample token','总增益','最佳候选增益','选择后悔值减少'],[[r['sample_token'],'%.4f'%r['selected_L2_gain'],'%.4f'%r['oracle_candidate_L2_gain'],'%.4f'%r['selection_regret_reduction']] for r in gain]),'',
 '行驶案例7604…：第三组与OEL都已经有约0.284–0.286m的候选，但分别选出0.731m与0.406m轨迹。绝大部分增益体现在更小的模式选择后悔值，不能单靠“生成了更准确候选”解释，也不能直接指认为attention导致。','',
 '停车案例028a…：第三组已有约0.014m候选，却最终选出4.904m轨迹；OEL最佳约0.051m，反而没有更优oracle候选，但正确选中它。第三组5个模式的保存分数为0，与原碰撞重评分的-999惩罚屏蔽行为一致；缺少重评分前原始logits，尚不能仅凭pkl确认每条模式被屏蔽的具体对象。OEL最高已保存原始检测分类分数约0.296，小于重评分的0.5阈值，提示检测低置信度导致避碰筛选弱化是必须排查的解释。此处不能预先把收益归因于更合理的Agent注意力。','',
 '[查看输出级模式干预图 PDF](mode_interventions.pdf) / [PNG](mode_interventions.png)。','', '## 对固定模式编号做输出级干预','', '已从两个实际检查点验证固定plan_anchor完全相同，因此可以保留一组候选轨迹，只替换最终选择的模式编号。这里没有交换隐空间特征，也没有重新计算碰撞分数；它检验输出级的可替代解释，不重现另一模型完整决策过程。','', table(['Sample token','候选轨迹来自','选择模式编号来自','干预后L2'],[[r['sample_token'],r['candidate_model'],r['mode_index_from_model'],'%.4f'%r['L2']] for r in counter]),'', '7604…中，在第三组候选上换用OEL模式编号即可得到约0.286m；在OEL候选上保留第三组模式编号也可得到约0.284m。两个变化都可能产生收益，说明不能把oracle/后悔值分解直接当成唯一机制归因。028a…中，第三组候选换用OEL模式编号即可从4.904m降至约0.014m；只换OEL候选、保留第三组模式编号反而约5.525m，该例的最终模式选择尤其关键。59ef…则提供另一个方向的例子：两模型最终都选模式1，L2从1.774降到1.012；收益发生在该模式轨迹本身的变化。即使其后悔值分解也显示选择项很大，也不能据此误称模式编号改变造成了收益。','', '## 怎样补出真正有解释力的中间一环','',
 '1. 对同一帧、相同历史窗口、相同解码设置，记录两模型每层的GT关联Agent K/V、每头ego→Agent attention、加权消息、Ego特征、规划回归候选、原始模式logits、碰撞惩罚与最终选择。先定位差异从哪一层出现。不能直接用不同模型query索引对应Agent。','',
 '2. 分开做A与V的干预。在同一模型中保持其他输入和记忆不变，只重分配Ego对目标Agent的注意力，或只移除该Agent的value消息；记录最终规划与重评分前logits变化。比较随机Agent、相同距离/类别、相同被移除注意力质量的对照，排除一般性破坏。只看attention热图或feature t-SNE是描述证据。','',
 '3. 若跨模型交换feature，必须处理隐空间基底不同的问题；原始feature直接互换会产生分布外输入，不能简单解释为机制证据。优先做模型内干预、按GT匹配的注意力干预，或验证后使用对齐映射。','',
 '4. 同时隔离后处理：比较统一rescore、关闭rescore诊断、以及重评分前原始模式选择。特别检查感知置信度降低是否仅使好轨迹不再被错误屏蔽。报告候选oracle和选中轨迹，避免把“选得更好”误写成“环境预测更准确”。','',
 '5. 用冻结共享交互模块、阻断Evo到某分支的梯度等受控训练对照，检验共享表征是否是必要路径；保持数据、Planning/Map监督、训练步数与随机种子一致。完整路径应有训练干预+内部测量+输出变化三类证据。','',
 '## 当前证据边界','',
 '- 已支持：Evo到共享时空网络存在梯度通路；已有真实batch记录可佐证。','- 已支持：已将展示案例拆分到候选回归、模式选择及后处理；各案例的作用不相同，不能统一归因于attention。','- 尚未支持：论文OEL检查点改变了哪一层ego attention或哪个Agent value。','- 尚未支持：该特征/注意力变化是Planning增益的必要原因。','- 原results.pkl没有这些内部特征及重评分前logits；需要额外带hook的前向/干预，不能从已保存轨迹倒推出attention机制。','',
 '复现：`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/mechanism_audit/audit_mechanism.py`。若/tmp原梯度记录已清理，已提取的小型JSON/CSV仍保留证据及SHA256；梯度记录与论文检查点的适用范围须保持区分。','']
 (OUT/'README.md').write_text('\n'.join(text));print(json.dumps({'scope':gr['scope'],'gradients':gr['groups'],'mode_gain':gain},indent=2),flush=True)
if __name__=='__main__':main()
