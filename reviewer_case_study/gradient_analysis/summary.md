# OEL-AD Gradient Path Analysis：真实训练对与独立验证帧

**本次实际运行了新前向/反向和单步更新。3个训练scene中的3个有效训练对，共8条原生Evo匹配；9个独立validation scene各取1帧，每帧带2个原生时序warmup。所有文件仅在reviewer_case_study/gradient_analysis，未修改原代码、配置、权重或实验结果。**

## 主要结果

1. **Evo确实可以通过共享参数影响原始Planning Scores。** 三个训练对中，backbone/FPN、Detection特征与回归/anchor encoder、Map特征及回归、Ego图像编码器、共享时序/Agent/Map attention、FFN/norm均收到Evo非零梯度；这些也参与Planning梯度路径。Planning分类/回归/status输出分支以及Planning anchor encoder的Evo梯度均为None，而非非零或人为置零。

2. **直接评分路径也经过自动微分核验。** 对一个同初始化、同训练对的新Evo梯度重放，在9个独立验证帧上计算`grad(raw GT-best margin) dot Evo step`，9帧均为非零；其中4帧局部margin增大、5帧减小。Motion回归输出分支的贡献均精确为0。这支持共享参数影响raw score的路径存在，但不证明方向总是有利。

3. **没有得到稳定的单步评分/选模改善。** Evo-only在27个训练方向×验证帧配对中，固定GT-best margin提高12次、降低15次；raw与重评分后的最终模式都未发生切换。全局共享梯度cosine随训练对为0.1908、−0.1401、0.0104，存在同向、冲突和近正交情况。不能预设Evo总会优化Planning评分。

4. **数值波动必须保留。** 无更新重复前向的最大raw-logit差值为0.000519276，固定margin范围为0.000176907。部分单步margin变化落在此波动量级内；“仅Motion输出更新”出现的微小raw-logit差值也与重放波动同量级，不能误解成Motion轨迹直接进入raw分类头。自动微分方向导数用于独立确认路径。

## 初始化、数据与单步协议

初始化为源域Stage2 checkpoint：`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth`，即适应开始时的共同初始化，**不是最终OEL checkpoint**。加载时strict=True，全部state_dict键匹配。架构/原生损失/evo_cfg来自已有OEL保存配置，仅在独立runtime中解析本机传感器/anchor路径。此选择用于在真实有效Evo匹配上检查适应路径，不能外推为最终OEL在整个Boston验证集的机制归因。

- Train原split共15,058帧，validation原split共3,727帧，scene交集为0。训练对与验证集既不同帧也不同scene。验证9帧在查看更新结果前固定抽取：Straight/Curved/Intersection各3帧、共9个scene。
- 每个训练方向都从同一初始化开始，互不累积；每个条件都恢复同一参数和BatchNorm缓冲区，清空所有原生instance bank/queue，再用固定两帧warmup和当前帧评估。训练对使用原train pipeline与固定seed；训练时为cold-start当前/下一帧对。
- L_plan：原生`loss_planning`返回的classification、regression、status三项之和，包含配置内各自权重；不加入Map、Detection、Motion GT loss。它并非完整原训练总损失。
- L_evo：未修改的`get_evo_loss()`原始Motion Compensation L1；更新时乘原配置λ=0.5，梯度范数报告未加权raw Evo。
- 单步采用stateless SGD，lr=7.5e-5、backbone lr×0.1，无momentum/weight decay/clip。这是隔离梯度影响的本地诊断，**不是原AdamW训练过程复现**，也没有保存新的模型权重。
- 精度FP32，关闭TF32，固定随机种子3407；原生自定义CUDA算子仍有重放差异，单独记录无更新重复。27个配对观测只有9个不同验证帧、3个训练方向，不能视为27个独立scene的统计检验。

| 训练方向 | 训练Sample token | 原生Evo匹配数 | L_plan | Raw L_evo | Planning原始熵 |
| --- | --- | --- | --- | --- | --- |
| 0 | 13c05679e38246bcba70a5dc4d0fb2c8 | 1 | 0.2516 | 0.07819 | 1.789 |
| 1 | 8995d0dfe3db4228a071482f87ba51c0 | 2 | 1.555 | 0.5861 | 1.788 |
| 2 | 1d73b1bfbacc4eda8f48cf3b14ce13e8 | 5 | 0.4277 | 0.6151 | 1.788 |

[训练样本与伪分支检查](training_samples.json)；[所有尝试](training_attempts.json)；[独立验证样本和warmup tokens](validation_manifest.json)；[完整协议](protocol.json)。8条匹配是原生伪标签关联得到的训练项，不冒称8个已人工核验的唯一Agent。

## 从当前实现得到的实际参数依赖

当前`SparseDriveHead.forward`分别产生det/map输出，再传入同一个`MotionPlanningHead.forward`。该head直接取det/map的instance_feature与anchor_embed；加入Ego图像特征后，统一执行实际operation_order中的共享temp_gnn、gnn、cross_gnn、FFN/norm。最后才对Agent/Ego特征切片形成motion_query和plan_query，送入相互独立的motion_reg、motion_cls、plan_cls、plan_reg、plan_status分支。这里是代码与实际参数名确认的共享，不依据论文默认结构推断。

实际operation_order：`temp_gnn → gnn → norm → cross_gnn → norm → ffn → norm → temp_gnn → gnn → norm → cross_gnn → norm → ffn → norm → temp_gnn → gnn → norm → cross_gnn → norm → ffn → norm → refine`。共享时序/Agent/Map交互各3层，最后只有1个refine输出模块，损失记录对应`planning_loss_*_0`。

Evo直接使用当前Detection xy + 最高分Motion模式的第1个增量，将其按真实位姿变换到下一帧坐标；从下一帧高置信检测中选中心距离<2m的最近目标做L1伪监督。Detection anchor embedding也影响Motion query。`get_motion_anchor`对Detection box进行detach，只切断该模板旋转路径，不切断Evo中直接使用当前box xy的路径。

Planning logits仅通过Python entropy阈值参与是否计算Evo的离散条件；attention Top-K索引、Motion argmax、最近邻匹配索引也不反传其选择操作。因此Evo没有经门控直接训练Planning分类输出分支；它更新共享特征变换参数后，后续前向的Planning输入和raw logits仍可改变。最终attention权重张量作为hard Top-K依据的grad为None，不代表共享attention参数没有梯度。

[依赖关系图PDF](figures/parameter_dependency_graph.pdf) / [PNG](figures/parameter_dependency_graph.png)；[可编辑Mermaid](dependency_graph.mmd)。当前源码定位：`models/sparsedrive.py:get_evo_loss`、`models/sparsedrive_head.py:forward`、`models/motion/motion_planning_head.py:forward/loss_planning`、`models/motion/motion_blocks.py:forward`及`models/motion/decoder.py:select/rescore`。文件SHA256见审计清单。

## 模块级梯度、覆盖率与cosine

覆盖率分母仅含requires_grad=True的参数。None表示无反向路径；zero表示生成了梯度张量但所有元素精确为0；frozen单独列出。另存逐元素非零覆盖率与abs(grad)>1e-12计数。cosine在两损失都到达的参数张量交集上计算，不以伪造零向量替代无梯度；任一范数为0时记N/A。

| 模块 | 可训练张量 | 冻结张量 | Plan非零覆盖% | Evo非零覆盖% | 平均Plan范数 | 平均Raw Evo范数 | 各训练对共享cosine范围 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| visual_backbone | 159 | 0 | 100 | 100 | 47.53 | 20.52 | -0.01933 ~ 0.2376 |
| visual_neck | 16 | 0 | 100 | 100 | 8.271 | 2.967 | -0.01032 ~ 0.1971 |
| detection_features_and_attention | 197 | 8 | 99.49 | 99.49 | 16.32 | 8.14 | -0.1661 ~ 0.1186 |
| detection_anchor_encoder | 64 | 0 | 100 | 100 | 16.82 | 12.44 | -0.4462 ~ 0.2815 |
| detection_box_regression | 90 | 0 | 100 | 100 | 22.74 | 12.26 | -0.2227 ~ 0.09398 |
| detection_classification | 60 | 0 | 0 | 0 | 0 | 0 | N/A |
| detection_quality | 60 | 0 | 0 | 0 | 0 | 0 | N/A |
| map_features_and_attention | 210 | 0 | 100 | 100 | 8.505 | 0.1675 | -0.3704 ~ 0.515 |
| map_regression | 90 | 0 | 100 | 100 | 6.745 | 0.1217 | -0.4502 ~ 0.5546 |
| map_classification | 60 | 0 | 0 | 0 | 0 | 0 | N/A |
| fixed_motion_planning_anchors | 0 | 3 | N/A | N/A | 0 | 0 | N/A |
| ego_image_encoder | 6 | 0 | 100 | 100 | 0.1183 | 0.002017 | -0.4391 ~ 0.1819 |
| shared_temporal_attention | 12 | 0 | 100 | 100 | 0.9418 | 0.04224 | -0.00986 ~ 0.0473 |
| shared_agent_attention | 12 | 0 | 100 | 100 | 2.978 | 0.05145 | -0.1405 ~ 0.07408 |
| shared_norm_ffn_projection | 44 | 0 | 100 | 100 | 8.955 | 0.2791 | -0.03368 ~ 0.09298 |
| shared_map_attention | 12 | 0 | 100 | 100 | 3.356 | 0.1318 | -0.04966 ~ 0.1043 |
| motion_classification_output | 10 | 0 | 0 | 0 | 0 | 0 | N/A |
| motion_regression_output | 6 | 0 | 0 | 94.44 | 0 | 1.16 | N/A |
| planning_classification_output | 10 | 0 | 100 | 0 | 0.04301 | 0 | N/A |
| planning_regression_output | 6 | 0 | 100 | 0 | 4.771 | 0 | N/A |
| planning_status_output | 6 | 0 | 100 | 0 | 8.991 | 0 | N/A |
| motion_anchor_encoder | 6 | 0 | 0 | 100 | 0 | 0.4397 | N/A |
| planning_anchor_encoder | 6 | 0 | 100 | 0 | 2.609 | 0 | N/A |
| unused_depth_branch | 6 | 0 | 0 | 0 | 0 | 0 | N/A |

| 训练方向 | 共享张量数 | 两者均非零张量数 | 全局共享cosine | 全部Plan梯度范数 | 全部Evo梯度范数 |
| --- | --- | --- | --- | --- | --- |
| 0 | 912 | 911 | 0.1908 | 39.35 | 14.6 |
| 1 | 912 | 911 | -0.1401 | 81.11 | 51.39 |
| 2 | 912 | 911 | 0.0104 | 64.25 | 21.07 |

表中模块范数/覆盖率为3个训练对的均值，cosine范围保留样本差异；热图cosine为每对cosine的均值。总Planning梯度同时包含回归/status目标，所以它与Evo的cosine不是GT-best score margin一定增大的充分条件。

[模块Gradient Flow热图](figures/module_gradient_flow.pdf) / [PNG](figures/module_gradient_flow.png)；[逐参数状态](parameter_gradients.csv)；[逐模块完整数值](module_gradients.csv)；[中间张量梯度路径](tensor_gradient_paths.csv)；[参数冻结清单](parameter_inventory.json)。

## 伪标签分支是否有梯度

已从源码和实际hook同时确认：`torch.no_grad()`覆盖下一帧`extract_feat`和deep-copied eval head；输出Detection box以及最终伪目标都不带grad_fn，next_img输入无梯度，teacher参数在Plan/Evo两次反向后均无grad。三个训练对全部通过这些检查。

但no_grad不等于eval：下一帧调用的是live backbone，仍处于train模式，实际每次改变159个BN缓冲区（running_mean/variance与计数器等），并可能消耗随机状态。此为缓冲区副作用，不是伪标签分支梯度。本实验在各条件验证前恢复全部初始buffers，并对每个episode固定RNG，因此不把BN差异混入参数更新效果。

## 四组单步更新和路径控制

| 条件 | 配对观测N | 独立训练方向 | 不同验证帧 | 平均Δ raw GT-best margin | 平均Δ raw regret(m) | 平均Δ post regret(m) | raw模式切换数 | post模式切换数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| evo_motion_output_only | 9 | 1 | 9 | 2.30471e-06 | -0.00019595 | -0.00019595 | 0 | 0 |
| evo_only | 27 | 3 | 9 | 5.7035e-05 | -0.00299751 | -0.00299751 | 0 | 0 |
| evo_shared_only | 9 | 1 | 9 | 3.83854e-05 | -0.00112814 | -0.00112814 | 0 | 0 |
| joint | 27 | 3 | 9 | -0.000145744 | -0.000107111 | -0.000107111 | 0 | 0 |
| no_update | 27 | 3 | 9 | 0 | 0 | 0 | 0 | 0 |
| plan_only | 27 | 3 | 9 | -0.000296637 | -0.00119959 | -0.00119959 | 0 | 0 |

主margin固定使用相同no-update候选的GT-best模式编号：`z[k*_0] − max(z[其他模式])`，避免更新后Oracle编号变化混淆评分变化。另存每组自身GT-best margin。正Δmargin较有利；负Δregret较有利。轨迹误差为项目Avg L2：1/2/3s前2/4/6点累计均值再平均。每帧只比较实际GT command下的六模式。

Evo-only平均Δmargin=5.7035e-05，12次提高、15次降低；平均Δregret约-0.00299751m。**本步所有主条件均无raw/post模式切换，所以regret的微小改变来自候选几何/Oracle误差变化及数值波动，不能称为“模式选得更好了”。**

两个附加条件只在训练方向0执行：`evo_shared_only`仅更新该训练对上Plan与Evo都到达的参数；`evo_motion_output_only`仅更新Motion回归输出分支。Evo对Planning分类参数始终为None，因此Evo-only不会直接改变这些输出权重。有限步logit变化必须结合no-update重放误差解读；不能将Motion-only控制中的微小差值归因于不存在的raw评分依赖。

[GT-best Margin配对变化](figures/gt_best_score_margin_changes.pdf) / [PNG](figures/gt_best_score_margin_changes.png)；[Raw/Post Regret变化](figures/selection_regret_changes.pdf)；[路径限制控制](figures/shared_parameter_controls.pdf)；[逐帧指标](validation_step_metrics.csv)；[六模式原始与重评分logits](six_mode_scores.csv)；[逐训练方向均值](per_training_direction_summary.csv)。

## 原始评分与Collision-aware Re-scoring

实际使用原生`use_rescore=True`，所有条件统一`correct_ego_box_offset=False`的旧行为，没有把历史不同decoder配置混入条件比较。完整记录raw logits、post logits与两者argmax。126条完整/附加条件输出中，14条至少有一个候选被原生−999惩罚，但当前选中模式未因此改变；raw与post指标仍分别保留，不把两者当成同一种分数。

六候选Planning prediction只做一次原生cumsum，最终输出核对与post argmax所对应候选完全一致。伪标签/Agent Detection输出没有被当作人工GT；Planning验证GT来自原验证infos中的人工轨迹转换。

## 原始Score的局部方向导数：独立于微小前后差值的路径证据

为避免把CUDA重放波动误判为真实影响，在训练方向0的相同初始化/训练对/seed上重新计算Evo梯度，再在9个验证帧对固定GT-best raw margin求梯度。计算`−sum lr(parameter) × 0.5 × <grad(margin), grad(Evo)>`。该量只使用自动微分，不从两个近似相等前向结果相减。

| 验证Sample token | 道路 | GT-best模式 | 局部预测Δmargin | Motion输出分支贡献 | 共同参数张量数 |
| --- | --- | --- | --- | --- | --- |
| 94409f21c30b4ccd84f86743a12a59fc | Straight | 1 | -5.190807e-06 | 0 | 912 |
| b3f2736955924349912e94bea892bfa1 | Straight | 1 | -1.736618e-05 | 0 | 912 |
| d64f8912414a41aea80bec7ab1ae5e75 | Straight | 2 | 7.731852e-05 | 0 | 912 |
| 6ad69d6ab5b44ca5a8ecabc3d7e38b83 | Curved | 1 | -2.254461e-05 | 0 | 912 |
| 6c57e112d5944e16bb9ac629510e0f50 | Curved | 2 | 5.849496e-06 | 0 | 912 |
| bbe816df9d2d43a7a12374386a8d6301 | Curved | 0 | 2.659553e-05 | 0 | 912 |
| 4c8b3add6f994bfebbf8585f725506b1 | Intersection | 3 | -2.368204e-05 | 0 | 912 |
| 421215a3574d445db2bac0574bb34b67 | Intersection | 0 | 2.6817e-07 | 0 | 912 |
| fb879538cc574e5094ccc39fa2953ef5 | Intersection | 5 | -8.667707e-08 | 0 | 912 |

全部9个margin都与Evo在912个参数张量上有共同路径；4个局部方向为正、5个为负，Motion回归输出分支贡献均为0。重新计算的raw Evo=0.07823944，主实验同训练对为0.078192，匹配数相同；存在小的CUDA计算差异。

注意：原生时序cache是detach的，方向导数仅覆盖当前验证帧的可微图；完整单步验证还会用更新后权重重跑warmup，因此不能要求它精确预测完整时序rollout的有限差分，也不能把它当作所有训练样本/最终checkpoint的因果收益估计。

[评分方向导数图](figures/raw_margin_directional_derivatives.pdf)；[逐帧数值](raw_margin_directional_derivatives.csv)；[按模块分解](raw_margin_directional_by_module.csv)；[补充协议](directional_derivative_protocol.json)。

## 数值重放与限制

相同参数的3次no-update重放，最大raw-logit范围0.0005192757、轨迹坐标范围0.009088516m、固定GT-best margin范围0.0001769066。这是有限重复下观测到的范围，不是严格误差上界或统计显著性阈值。部分很小的改善/退化不具备可分辨性，因此报告同时提供无更新重放和直接VJP证据。

目前只能得出“Evo存在通过共享特征变换参数改变raw Planning Scores的路径”。不能从3个单步方向推断长期训练一定改善Scores/Selection，更不能证明过去整验证集的收益全部由这条路径解释。

## 三组真实六模式案例

可视化案例在完整统计之后按每种道路中|Evo Δmargin|最大者选择，用于显示评分和轨迹如何变化；不改变9帧固定验证队列，不人为修改预测/GT，也不承诺选中的案例均改善。每个面板依次显示真实六候选/GT、raw logits、相对no-update的逐模式logit变化。模式编号从0开始，黑星标记固定baseline GT-best。

| 道路 | 训练方向 | Sample token | Δmargin | 六模式图 |
| --- | --- | --- | --- | --- |
| Straight | 1 | d64f8912414a41aea80bec7ab1ae5e75 | -0.0012629 | [PDF](cases/d64f8912414a41aea80bec7ab1ae5e75/six_mode_scores.pdf) / [PNG](cases/d64f8912414a41aea80bec7ab1ae5e75/six_mode_scores.png) |
| Curved | 1 | 6c57e112d5944e16bb9ac629510e0f50 | 0.00174117 | [PDF](cases/6c57e112d5944e16bb9ac629510e0f50/six_mode_scores.pdf) / [PNG](cases/6c57e112d5944e16bb9ac629510e0f50/six_mode_scores.png) |
| Intersection | 1 | fb879538cc574e5094ccc39fa2953ef5 | -0.000520945 | [PDF](cases/fb879538cc574e5094ccc39fa2953ef5/six_mode_scores.pdf) / [PNG](cases/fb879538cc574e5094ccc39fa2953ef5/six_mode_scores.png) |

## 复现与核验

```bash
CUDA_VISIBLE_DEVICES=1 bash reviewer_case_study/gradient_analysis/run.sh
```

所用Python环境默认为项目相邻Anaconda/envs/sparsedrive；脚本将自身CUDA allocator限制在可见设备总显存15%。请按实际空闲设备设置CUDA_VISIBLE_DEVICES。整个流程只在本目录生成结果，不写新模型权重。

主要脚本：runtime.py、run_diagnostic.py、gradient_paths.py、score_directional_derivative.py、summarize_results.py、plot_results.py、write_report.py、validate_results.py。源码/权重输入审计见input_manifest.json与dependency_source_audit.json；原始逐帧输出见validation_outputs.pt。最终核验见validation_results.json。
