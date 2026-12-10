# 模型内部时序一致性：不使用感知／预测 GT

**本实验直接检验当前Motion预测的下一帧Top-10位置，与下一帧Perception输出之间的模型内部自洽性。所有Agent选择、伪目标匹配和残差计算均不使用人工检测框、Agent未来轨迹、GT类别或GT身份。**

**原生函数含空分支的返回均值最低为OEL-AD（0.071），该方法89.79%的调用批次无有效匹配并返回零。原生返回值与非空匹配几何残差须分别解释。**

- **Native get_evo_loss replay (eval)**：非空帧条件L1最低为 **Zero-shot**。此无Agent GT的口径仍未显示OEL-AD条件残差均值最低。
- **Continuous next-frame detection**：非空帧条件L1最低为 **Zero-shot**。此无Agent GT的口径仍未显示OEL-AD条件残差均值最低。

## 与上一版GT关联诊断的区别

上一版主要残差也以模型下一帧检测为目标，但借助GT确认跨帧/跨模型同一Agent，回答“同一批真实目标上的几何一致性”。本实验完全取消该身份筛选，按各模型自己的Attention Top-10和空间最近邻匹配，回答用户要求的“模型内部Motion/Perception是否协调”。GT关联误差与模型内部残差回答不同问题。

## 按实际训练代码定义

1. 当前Detection原始类别置信度预选50个Query，取最后gnn层Ego→Agent Attention的Top-10；从每个Query的最高Motion Score模式取首个未来增量，加当前检测中心得到下一时刻预测位置。
2. 使用当前/下一帧的传感器位姿与标定，把预测位置补z=0后变换到下一帧LiDAR坐标系。位姿是坐标变换输入，不是Agent感知／预测GT。
3. 下一帧所有900个检测Query中，取原始分类sigmoid最大值严格>0.4的预测中心作为伪目标，不使用质量调整分数、GT、类别一致性或GT身份。每个Top-10预测独立取最近伪目标，距离严格<2m才成功；允许多个预测匹配同一伪目标，与get_evo_loss一致。
4. 原生Planning命令分支的六模态原始logits softmax熵严格>0.2才参与。仅保留原代码用于选择命令分支的导航命令gt_ego_fut_cmd，不将ego未来轨迹或Agent GT输入网络与匹配器。
5. 对一个非空有效帧：L1 = mean(|dx|, |dy|)，即所有成功匹配Query的两个坐标一起求均值；L2另取欧式距离均值。主汇总先逐帧计算，再对非空帧等权平均，附scene-cluster bootstrap1,000次、seed=0的95%CI；另存按Query加权的均值。
6. 样本只依同scene、0.4<dt<0.6s确定，共 **3,528个相邻帧对/模型**，不要求检测GT可用，也不要求Agent未来或Ego未来GT完整。输入覆盖Boston全部3,727帧、94个scene。每模型名义Top-10总数为35,280个Query对。

## 两种下一帧Detection分支

- **Native get_evo_loss replay（主实现核对）**：实际调用项目原生get_evo_loss。它deepcopy当前Head，将临时Head设为eval，用下一帧图像和对应投影/位姿前向，产生停止梯度的检测伪目标。当前模型冻结、eval、no-grad，不训练、不调用检测／预测GT loss，不更新BN；因此这是eval状态下对原生函数的重放，不声称复现训练模式的随机增强、Dropout、BN或优化过程。
- **Continuous（部署诊断）**：取连续推理中真实下一帧的Detection输出，以完全相同的Top-10、原始分数阈值、距离门控和L1定义计算；没有任何GT身份匹配。复用已保存900-Query原始输出，并以sample token和时间戳对应。
- **原代码时间戳行为保留**：get_evo_loss浅复制当前data，只替换下一帧img_metas/projection_mat/image_wh，并未替换顶层timestamp。因此原生临时Head收到的顶层timestamp仍为当前时刻，真实下一帧时间另存。此次不修改原代码，也不暗中修正这一行为；这也是原生临时分支与连续下一帧分支不同的原因之一。

## 完全无Agent GT的实际结果

| 协议 | 方法 | 相邻帧对 | 下一帧有高分伪目标的帧 | 有匹配帧 | 有效Query对 | 匹配比例% | 条件帧均L1(m) | 条件帧均L2(m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Native get_evo_loss replay (eval) | Zero-shot | 3528 | 3528 | 3446 | 19514 | 55.31 | 0.289 | 0.481 |
| Native get_evo_loss replay (eval) | Planning-only | 3528 | 2440 | 1684 | 6988 | 19.81 | 0.632 | 1.002 |
| Native get_evo_loss replay (eval) | OEL-AD | 3528 | 105 | 50 | 117 | 0.33 | 0.694 | 1.101 |
| Continuous next-frame detection | Zero-shot | 3528 | 3528 | 3493 | 21635 | 61.32 | 0.253 | 0.423 |
| Continuous next-frame detection | Planning-only | 3528 | 2020 | 1381 | 5219 | 14.79 | 0.666 | 1.061 |
| Continuous next-frame detection | OEL-AD | 3528 | 90 | 52 | 119 | 0.34 | 0.720 | 1.165 |

匹配比例分母为K×全部有效相邻帧对；另存熵门控后的分母和有效场景数。上表每方法使用自己的Top-10，符合内部协调的定义；不同方法有效目标数差异通过覆盖率明确披露。空匹配为N/A，不作为零几何误差混入条件均值。

## 同一批共同非空帧上的比较

| 协议 | 方法 | 共同有效帧 | 有效Query对 | 条件帧均L1(m) | 条件帧均L2(m) |
| --- | --- | --- | --- | --- | --- |
| Native get_evo_loss replay (eval) | Zero-shot | 2 | 13 | 0.136 | 0.205 |
| Native get_evo_loss replay (eval) | Planning-only | 2 | 6 | 0.703 | 1.131 |
| Native get_evo_loss replay (eval) | OEL-AD | 2 | 5 | 0.812 | 1.247 |
| Continuous next-frame detection | Zero-shot | 0 | 0 | N/A | N/A |
| Continuous next-frame detection | Planning-only | 0 | 0 | N/A | N/A |
| Continuous next-frame detection | OEL-AD | 0 | 0 | N/A | N/A |

这个补充控制比较帧相同，每方法仍使用自己模型的Top-10和伪目标，不引入GT物体身份。配对改善量、CI及胜率见paired_common_active_frames.csv；模型输出相互一致本身不能替代独立的Planning准确性评价。

## 原生零返回与标量核对

| 方法 | 原生函数调用批次数 | 含空分支的原生返回均值 | 无有效匹配批次比例% |
| --- | --- | --- | --- |
| Zero-shot | 480 | 0.286 | 0.00 |
| Planning-only | 480 | 0.638 | 0.62 |
| OEL-AD | 480 | 0.071 | 89.79 |

原生get_evo_loss对一个完全无匹配的batch返回0×ref_tensor.sum()，用于维持计算图。该标量行为如实记录，但不能将无目标／无匹配的零返回解释为位置完全一致。此附表是原函数标量审计，包含末帧／padding槽位；它们不进入上述有效相邻帧对残差统计，也不将这个附表当成总体几何误差。

## 核验和可复现文件

- 实际核对1440次原生函数调用：独立逐样本重算结果与原生F.l1_loss(pred,target)参数及batch返回相等；临时Head与live Head不同、处于eval、伪目标无GT输入，首批检查live缓存未被临时分支修改。
- PairFrame传入模型的数据采用白名单：图像、投影、尺寸、时间戳、传感器位姿和导航命令；GT框、GT标签、Agent未来轨迹／mask、instance GT身份均未传入。离线分析先将annotation裁成token、scene、timestamp和传感器位姿字段，不读取Agent GT字段。
- [主图：内部残差与覆盖率](figures/internal_consistency_and_coverage.pdf) / [PNG](figures/internal_consistency_and_coverage.png)；[共同非空帧](figures/common_active_frames.pdf)；[原生零返回审计](figures/native_scalar_and_empty_returns.pdf)。
- [全部均值、数量和CI](summary_by_protocol.csv)；[共同有效帧配对统计](paired_common_active_frames.csv)；[连续逐帧](continuous_frame_metrics.csv)／[逐Query](continuous_query_metrics.csv)；[原生逐帧](native_frame_metrics.csv)／[逐Query](native_query_metrics.csv)。
- [原生batch返回及逐批核对](native_batch_returns.csv)、[协议](protocol.json)、[验证结果](validation_results.json)。原生捕获的Top-10位置和全部下一帧900个检测中心／分数保存在native_inference/{method}/{scene_token}.npz。
- 所有新增代码与结果在本目录；原项目代码、配置、三个模型权重和旧结果未修改。重现：`bash reviewer_case_study/temporal_consistency/model_internal_consistency/run.sh`。
