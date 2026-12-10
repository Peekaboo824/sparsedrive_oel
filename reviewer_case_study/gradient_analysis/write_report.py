#!/usr/bin/env python
"""Report measured current-code paths without presupposing score improvement."""
import csv,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent


def read(name):return list(csv.DictReader(open(OUT/name)))
def fmt(x,n=4):
    try:return f'{float(x):.{n}g}'
    except (ValueError,TypeError):return 'N/A'

def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    protocol=json.loads((OUT/'protocol.json').read_text());training=json.loads((OUT/'training_samples.json').read_text());groups=read('module_gradients.csv');globalcos=read('global_gradient_alignment.csv')
    steps=read('single_step_summary.csv');metrics=read('validation_step_metrics.csv');noise=read('no_update_repeat_noise.csv');direct=read('raw_margin_directional_derivatives.csv');cases=read('representative_cases.csv');direction=json.loads((OUT/'directional_derivative_protocol.json').read_text())
    groupnames=list(dict.fromkeys(r['group'] for r in groups));module_table=[]
    for name in groupnames:
        rr=[r for r in groups if r['group']==name]
        mean=lambda k:float(np.mean([float(r[k]) for r in rr if r[k]!=''])) if any(r[k]!='' for r in rr) else None
        cs=[float(r['shared_gradient_cosine']) for r in rr if r['shared_gradient_cosine']!='']
        module_table.append([name,rr[0]['trainable_parameter_tensors'],rr[0]['frozen_parameter_tensors'],fmt(mean('plan_nonzero_tensor_coverage_pct')),fmt(mean('evo_nonzero_tensor_coverage_pct')),fmt(mean('plan_grad_norm')),fmt(mean('evo_grad_norm')),fmt(min(cs))+' ~ '+fmt(max(cs)) if cs else 'N/A'])
    allsteps=[r for r in steps if r['scenario']=='All'];noiseZ=max(float(r['raw_logits_noise_range']) for r in noise);noiseXY=max(float(r['candidate_xy_noise_range_m']) for r in noise);noiseM=max(float(r['raw_fixed_margin_noise_range']) for r in noise)
    pos=sum(float(r['predicted_margin_change_along_Evo_step'])>0 for r in direct);neg=len(direct)-pos
    evo=next(r for r in allsteps if r['arm']=='evo_only');recscore=sum(int(r['n_rescore_penalized_modes'])>0 for r in metrics)
    text=['# OEL-AD Gradient Path Analysis：真实训练对与独立验证帧','',
          '**本次实际运行了新前向/反向和单步更新。3个训练scene中的3个有效训练对，共8条原生Evo匹配；9个独立validation scene各取1帧，每帧带2个原生时序warmup。所有文件仅在reviewer_case_study/gradient_analysis，未修改原代码、配置、权重或实验结果。**','',
          '## 主要结果','',
          '1. **Evo确实可以通过共享参数影响原始Planning Scores。** 三个训练对中，backbone/FPN、Detection特征与回归/anchor encoder、Map特征及回归、Ego图像编码器、共享时序/Agent/Map attention、FFN/norm均收到Evo非零梯度；这些也参与Planning梯度路径。Planning分类/回归/status输出分支以及Planning anchor encoder的Evo梯度均为None，而非非零或人为置零。','',
          f"2. **直接评分路径也经过自动微分核验。** 对一个同初始化、同训练对的新Evo梯度重放，在9个独立验证帧上计算`grad(raw GT-best margin) dot Evo step`，9帧均为非零；其中{pos}帧局部margin增大、{neg}帧减小。Motion回归输出分支的贡献均精确为0。这支持共享参数影响raw score的路径存在，但不证明方向总是有利。",'',
          '3. **没有得到稳定的单步评分/选模改善。** Evo-only在27个训练方向×验证帧配对中，固定GT-best margin提高12次、降低15次；raw与重评分后的最终模式都未发生切换。全局共享梯度cosine随训练对为0.1908、−0.1401、0.0104，存在同向、冲突和近正交情况。不能预设Evo总会优化Planning评分。','',
          f"4. **数值波动必须保留。** 无更新重复前向的最大raw-logit差值为{fmt(noiseZ,6)}，固定margin范围为{fmt(noiseM,6)}。部分单步margin变化落在此波动量级内；“仅Motion输出更新”出现的微小raw-logit差值也与重放波动同量级，不能误解成Motion轨迹直接进入raw分类头。自动微分方向导数用于独立确认路径。",'',
          '## 初始化、数据与单步协议','',
          f"初始化为源域Stage2 checkpoint：`{protocol['checkpoint_initialization']}`，即适应开始时的共同初始化，**不是最终OEL checkpoint**。加载时strict=True，全部state_dict键匹配。架构/原生损失/evo_cfg来自已有OEL保存配置，仅在独立runtime中解析本机传感器/anchor路径。此选择用于在真实有效Evo匹配上检查适应路径，不能外推为最终OEL在整个Boston验证集的机制归因。",'',
          '- Train原split共15,058帧，validation原split共3,727帧，scene交集为0。训练对与验证集既不同帧也不同scene。验证9帧在查看更新结果前固定抽取：Straight/Curved/Intersection各3帧、共9个scene。','- 每个训练方向都从同一初始化开始，互不累积；每个条件都恢复同一参数和BatchNorm缓冲区，清空所有原生instance bank/queue，再用固定两帧warmup和当前帧评估。训练对使用原train pipeline与固定seed；训练时为cold-start当前/下一帧对。','- L_plan：原生`loss_planning`返回的classification、regression、status三项之和，包含配置内各自权重；不加入Map、Detection、Motion GT loss。它并非完整原训练总损失。','- L_evo：未修改的`get_evo_loss()`原始Motion Compensation L1；更新时乘原配置λ=0.5，梯度范数报告未加权raw Evo。','- 单步采用stateless SGD，lr=7.5e-5、backbone lr×0.1，无momentum/weight decay/clip。这是隔离梯度影响的本地诊断，**不是原AdamW训练过程复现**，也没有保存新的模型权重。','- 精度FP32，关闭TF32，固定随机种子3407；原生自定义CUDA算子仍有重放差异，单独记录无更新重复。27个配对观测只有9个不同验证帧、3个训练方向，不能视为27个独立scene的统计检验。','',
          table(['训练方向','训练Sample token','原生Evo匹配数','L_plan','Raw L_evo','Planning原始熵'],[[r['trial'],r['sample_token'],r['n_matched_agents'],fmt(r['L_plan']),fmt(r['raw_evo']),fmt(r['raw_entropy'])] for r in training]),'',
          '[训练样本与伪分支检查](training_samples.json)；[所有尝试](training_attempts.json)；[独立验证样本和warmup tokens](validation_manifest.json)；[完整协议](protocol.json)。8条匹配是原生伪标签关联得到的训练项，不冒称8个已人工核验的唯一Agent。','',
          '## 从当前实现得到的实际参数依赖','',
          '当前`SparseDriveHead.forward`分别产生det/map输出，再传入同一个`MotionPlanningHead.forward`。该head直接取det/map的instance_feature与anchor_embed；加入Ego图像特征后，统一执行实际operation_order中的共享temp_gnn、gnn、cross_gnn、FFN/norm。最后才对Agent/Ego特征切片形成motion_query和plan_query，送入相互独立的motion_reg、motion_cls、plan_cls、plan_reg、plan_status分支。这里是代码与实际参数名确认的共享，不依据论文默认结构推断。','',
          '实际operation_order：`'+' → '.join(protocol['operation_order'])+'`。共享时序/Agent/Map交互各3层，最后只有1个refine输出模块，损失记录对应`planning_loss_*_0`。','',
          'Evo直接使用当前Detection xy + 最高分Motion模式的第1个增量，将其按真实位姿变换到下一帧坐标；从下一帧高置信检测中选中心距离<2m的最近目标做L1伪监督。Detection anchor embedding也影响Motion query。`get_motion_anchor`对Detection box进行detach，只切断该模板旋转路径，不切断Evo中直接使用当前box xy的路径。','',
          'Planning logits仅通过Python entropy阈值参与是否计算Evo的离散条件；attention Top-K索引、Motion argmax、最近邻匹配索引也不反传其选择操作。因此Evo没有经门控直接训练Planning分类输出分支；它更新共享特征变换参数后，后续前向的Planning输入和raw logits仍可改变。最终attention权重张量作为hard Top-K依据的grad为None，不代表共享attention参数没有梯度。','',
          '[依赖关系图PDF](figures/parameter_dependency_graph.pdf) / [PNG](figures/parameter_dependency_graph.png)；[可编辑Mermaid](dependency_graph.mmd)。当前源码定位：`models/sparsedrive.py:get_evo_loss`、`models/sparsedrive_head.py:forward`、`models/motion/motion_planning_head.py:forward/loss_planning`、`models/motion/motion_blocks.py:forward`及`models/motion/decoder.py:select/rescore`。文件SHA256见审计清单。','',
          '## 模块级梯度、覆盖率与cosine','',
          '覆盖率分母仅含requires_grad=True的参数。None表示无反向路径；zero表示生成了梯度张量但所有元素精确为0；frozen单独列出。另存逐元素非零覆盖率与abs(grad)>1e-12计数。cosine在两损失都到达的参数张量交集上计算，不以伪造零向量替代无梯度；任一范数为0时记N/A。','',
          table(['模块','可训练张量','冻结张量','Plan非零覆盖%','Evo非零覆盖%','平均Plan范数','平均Raw Evo范数','各训练对共享cosine范围'],module_table),'',
          table(['训练方向','共享张量数','两者均非零张量数','全局共享cosine','全部Plan梯度范数','全部Evo梯度范数'],[[r['trial'],r['shared_parameter_tensors'],r['shared_nonzero_parameter_tensors'],fmt(r['shared_gradient_cosine']),fmt(r['plan_total_grad_norm']),fmt(r['evo_total_grad_norm'])] for r in globalcos]),'',
          '表中模块范数/覆盖率为3个训练对的均值，cosine范围保留样本差异；热图cosine为每对cosine的均值。总Planning梯度同时包含回归/status目标，所以它与Evo的cosine不是GT-best score margin一定增大的充分条件。','',
          '[模块Gradient Flow热图](figures/module_gradient_flow.pdf) / [PNG](figures/module_gradient_flow.png)；[逐参数状态](parameter_gradients.csv)；[逐模块完整数值](module_gradients.csv)；[中间张量梯度路径](tensor_gradient_paths.csv)；[参数冻结清单](parameter_inventory.json)。','',
          '## 伪标签分支是否有梯度','',
          '已从源码和实际hook同时确认：`torch.no_grad()`覆盖下一帧`extract_feat`和deep-copied eval head；输出Detection box以及最终伪目标都不带grad_fn，next_img输入无梯度，teacher参数在Plan/Evo两次反向后均无grad。三个训练对全部通过这些检查。','',
          '但no_grad不等于eval：下一帧调用的是live backbone，仍处于train模式，实际每次改变159个BN缓冲区（running_mean/variance与计数器等），并可能消耗随机状态。此为缓冲区副作用，不是伪标签分支梯度。本实验在各条件验证前恢复全部初始buffers，并对每个episode固定RNG，因此不把BN差异混入参数更新效果。','',
          '## 四组单步更新和路径控制','',
          table(['条件','配对观测N','独立训练方向','不同验证帧','平均Δ raw GT-best margin','平均Δ raw regret(m)','平均Δ post regret(m)','raw模式切换数','post模式切换数'],[[r['arm'],r['n_paired_evaluations'],r['n_training_directions'],r['n_unique_validation_frames'],fmt(r['mean_delta_fixed_GT_best_margin'],6),fmt(r['mean_delta_raw_regret_m'],6),fmt(r['mean_delta_post_regret_m'],6),r['n_raw_mode_changed_from_no_update'],r['n_post_mode_changed_from_no_update']] for r in allsteps]),'',
          '主margin固定使用相同no-update候选的GT-best模式编号：`z[k*_0] − max(z[其他模式])`，避免更新后Oracle编号变化混淆评分变化。另存每组自身GT-best margin。正Δmargin较有利；负Δregret较有利。轨迹误差为项目Avg L2：1/2/3s前2/4/6点累计均值再平均。每帧只比较实际GT command下的六模式。','',
          f"Evo-only平均Δmargin={fmt(evo['mean_delta_fixed_GT_best_margin'],6)}，12次提高、15次降低；平均Δregret约{fmt(evo['mean_delta_raw_regret_m'],6)}m。**本步所有主条件均无raw/post模式切换，所以regret的微小改变来自候选几何/Oracle误差变化及数值波动，不能称为“模式选得更好了”。**",'',
          '两个附加条件只在训练方向0执行：`evo_shared_only`仅更新该训练对上Plan与Evo都到达的参数；`evo_motion_output_only`仅更新Motion回归输出分支。Evo对Planning分类参数始终为None，因此Evo-only不会直接改变这些输出权重。有限步logit变化必须结合no-update重放误差解读；不能将Motion-only控制中的微小差值归因于不存在的raw评分依赖。','',
          '[GT-best Margin配对变化](figures/gt_best_score_margin_changes.pdf) / [PNG](figures/gt_best_score_margin_changes.png)；[Raw/Post Regret变化](figures/selection_regret_changes.pdf)；[路径限制控制](figures/shared_parameter_controls.pdf)；[逐帧指标](validation_step_metrics.csv)；[六模式原始与重评分logits](six_mode_scores.csv)；[逐训练方向均值](per_training_direction_summary.csv)。','',
          '## 原始评分与Collision-aware Re-scoring','',
          f"实际使用原生`use_rescore=True`，所有条件统一`correct_ego_box_offset=False`的旧行为，没有把历史不同decoder配置混入条件比较。完整记录raw logits、post logits与两者argmax。126条完整/附加条件输出中，{recscore}条至少有一个候选被原生−999惩罚，但当前选中模式未因此改变；raw与post指标仍分别保留，不把两者当成同一种分数。",'',
          '六候选Planning prediction只做一次原生cumsum，最终输出核对与post argmax所对应候选完全一致。伪标签/Agent Detection输出没有被当作人工GT；Planning验证GT来自原验证infos中的人工轨迹转换。','',
          '## 原始Score的局部方向导数：独立于微小前后差值的路径证据','',
          '为避免把CUDA重放波动误判为真实影响，在训练方向0的相同初始化/训练对/seed上重新计算Evo梯度，再在9个验证帧对固定GT-best raw margin求梯度。计算`−sum lr(parameter) × 0.5 × <grad(margin), grad(Evo)>`。该量只使用自动微分，不从两个近似相等前向结果相减。','',
          table(['验证Sample token','道路','GT-best模式','局部预测Δmargin','Motion输出分支贡献','共同参数张量数'],[[r['sample_token'],r['scenario'],r['fixed_baseline_oracle_mode'],fmt(r['predicted_margin_change_along_Evo_step'],7),fmt(r['motion_output_branch_contribution']),r['n_parameters_with_both_margin_and_Evo_grad']] for r in direct]),'',
          f"全部9个margin都与Evo在912个参数张量上有共同路径；{pos}个局部方向为正、{neg}个为负，Motion回归输出分支贡献均为0。重新计算的raw Evo={fmt(direction['replayed_raw_evo'],7)}，主实验同训练对为{fmt(direction['main_run_raw_evo'],7)}，匹配数相同；存在小的CUDA计算差异。",'',
          '注意：原生时序cache是detach的，方向导数仅覆盖当前验证帧的可微图；完整单步验证还会用更新后权重重跑warmup，因此不能要求它精确预测完整时序rollout的有限差分，也不能把它当作所有训练样本/最终checkpoint的因果收益估计。','',
          '[评分方向导数图](figures/raw_margin_directional_derivatives.pdf)；[逐帧数值](raw_margin_directional_derivatives.csv)；[按模块分解](raw_margin_directional_by_module.csv)；[补充协议](directional_derivative_protocol.json)。','',
          '## 数值重放与限制','',
          f"相同参数的3次no-update重放，最大raw-logit范围{fmt(noiseZ,7)}、轨迹坐标范围{fmt(noiseXY,7)}m、固定GT-best margin范围{fmt(noiseM,7)}。这是有限重复下观测到的范围，不是严格误差上界或统计显著性阈值。部分很小的改善/退化不具备可分辨性，因此报告同时提供无更新重放和直接VJP证据。",'',
          '目前只能得出“Evo存在通过共享特征变换参数改变raw Planning Scores的路径”。不能从3个单步方向推断长期训练一定改善Scores/Selection，更不能证明过去整验证集的收益全部由这条路径解释。','',
          '## 三组真实六模式案例','',
          '可视化案例在完整统计之后按每种道路中|Evo Δmargin|最大者选择，用于显示评分和轨迹如何变化；不改变9帧固定验证队列，不人为修改预测/GT，也不承诺选中的案例均改善。每个面板依次显示真实六候选/GT、raw logits、相对no-update的逐模式logit变化。模式编号从0开始，黑星标记固定baseline GT-best。','',
          table(['道路','训练方向','Sample token','Δmargin','六模式图'],[[r['scenario'],r['trial'],r['sample_token'],fmt(r['delta_fixed_GT_best_margin'],6),f"[PDF](cases/{r['sample_token']}/six_mode_scores.pdf) / [PNG](cases/{r['sample_token']}/six_mode_scores.png)"] for r in cases]),'',
          '## 复现与核验','',
          '```bash','CUDA_VISIBLE_DEVICES=1 bash reviewer_case_study/gradient_analysis/run.sh','```','',
          '所用Python环境默认为项目相邻Anaconda/envs/sparsedrive；脚本将自身CUDA allocator限制在可见设备总显存15%。请按实际空闲设备设置CUDA_VISIBLE_DEVICES。整个流程只在本目录生成结果，不写新模型权重。','',
          '主要脚本：runtime.py、run_diagnostic.py、gradient_paths.py、score_directional_derivative.py、summarize_results.py、plot_results.py、write_report.py、validate_results.py。源码/权重输入审计见input_manifest.json与dependency_source_audit.json；原始逐帧输出见validation_outputs.pt。最终核验见validation_results.json。','']
    (OUT/'summary.md').write_text('\n'.join(text));print('Wrote',OUT/'summary.md',flush=True)


if __name__=='__main__':main()
