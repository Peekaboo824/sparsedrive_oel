# 跨帧位置一致性：机制展示与真实结果

**结论：可以展示局部一致性改善与Planning收益同时出现，但本批结果不支持“全局一致性提高，因此Planning提高”的强因果结论。**下列图是真实保存结果；原生BEV直接调用项目tools/visualization/visualize.py的Visualizer.add_vis，未修改源码。一致性三点图是另外绘制的科学诊断面板。

## 怎么展示

对同一GT Agent，将时刻t预测的第一个未来点（约0.5秒）通过真实自车位姿变换到t+1的LiDAR坐标系，与t+1检测中心同时绘制。蓝三角是预测点，红方块是下一帧模型检测中心，黑星是下一帧人工GT中心；紫线长度表示一致性残差。图上方保留原始原生BEV和自车Planning 3秒L2。下一帧检测只是模型伪参照，不能称为真实位置。

`e_cons = || T_(t→t+1) [p_hat_(t+1|t), z=0, 1] - d_hat_(t+1) ||_2`。同时报告预测点到人工GT、下一帧检测到人工GT的误差，避免两个估计都错但一致。实际Evo训练损失是成功匹配目标的逐坐标mean L1；本分析同时保留L1/L2，图用L2米制距离。

关联依据：当前帧及下一帧均按同类、置信度降序、中心<2m一对一匹配人工GT，跨帧使用相同GT instance index；只比较三个模型在两帧都匹配到的共同目标。没有用不同模型query索引或各自最近邻伪目标作为共同身份。轨迹选择最高分模式，不看GT；trajs_3d已累计并加检测中心，不再cumsum。投影z=0严格沿用get_evo_loss实现。

## 全体结果与覆盖率

| 协议阈值 | 可用相邻帧对 | 有共同目标的帧对 | 共同GT-agent样本对 | Zero-shot一致性L2 | 第三组一致性L2 | OEL一致性L2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 3066 | 20 | 20 | 0.186 | 1.863 | 2.483 |
| 0.05 | 3066 | 1693 | 3547 | 0.491 | 2.369 | 2.977 |

0.2是原定分析协议；0.05只是明确标注的低置信度敏感性诊断，不能当成检测性能恢复。两个阈值的共同集合不同，不能直接跨阈值比较均值。共同目标的三模型平均一致性均未显示OEL优于第三组。遗漏大量未检出的目标会产生条件样本选择偏差，故这些统计也不是对全部Agent的无偏评价。

逐帧一致性增益（第三组减OEL）与Planning增益的探索性Spearman相关：0.2协议rho=-0.223；0.05协议rho=-0.135。均不是支持性正相关。同一scene内帧高度相关，本报告不据普通逐帧p值进行显著性或因果宣称。

预先明确的局部筛选：几何相关目标、一致性相对第三组改善≥0.2m、预测到GT相对第三组改善≥0.2m、Planning相对第三组及Zero-shot均改善≥0.3m，且下一帧检测到GT误差不能比第三组恶化超过0.2m。0.2协议得到2个Agent样本对（1个scene），但都没有同时在一致性及预测GT误差上超过Zero-shot；0.05诊断得到45个Agent样本对（29个scene），其中4个样本对（3个scene）还同时在一致性及预测GT误差上超过Zero-shot。以下为少量探索性展示，不是全体成功率。

## 实际图像与数值

### 7586016dd8d4458aba6f7a88b3ab21b4

GT Agent #6149；下一帧token `1a9894a106fe444c9f35126426563d43`；阈值0.2；GT行为stationary。

| 方法 | 一致性L2(m) | 预测到人工GT(m) | 下一帧检测到GT(m) | Planning 3s L2(m) | 下一帧检测分数 |
| --- | --- | --- | --- | --- | --- |
| zeroshot | 0.011 | 0.469 | 0.472 | 0.983 | 0.769 |
| planning_only | 1.636 | 1.128 | 0.530 | 2.867 | 0.269 |
| oel | 0.955 | 0.487 | 0.477 | 0.003 | 0.222 |

[一致性图PNG](figures/7586016dd8d4458aba6f7a88b3ab21b4_agent6149_score0.2.png) / [PDF](figures/7586016dd8d4458aba6f7a88b3ab21b4_agent6149_score0.2.pdf)。

该例只支持相对第三组的局部改善，OEL一致性仍差于Zero-shot。不能声称三模型之间一致性越好、规划就必然越好。

该下一帧OEL已保存候选的最高原始分类置信度为0.257；原始分类分数>0.4的已保存候选数为0。仅检查候选池可用性，不将分类分数数组逐项配对到质量重排后的框。

### 7604e0f172d94493ae80b31770f6550d

GT Agent #12670；下一帧token `edfef5d57bc04907a10cdba6837ccd5c`；阈值0.05；GT行为moving。

| 方法 | 一致性L2(m) | 预测到人工GT(m) | 下一帧检测到GT(m) | Planning 3s L2(m) | 下一帧检测分数 |
| --- | --- | --- | --- | --- | --- |
| zeroshot | 3.782 | 4.084 | 0.316 | 1.364 | 0.654 |
| planning_only | 10.969 | 9.818 | 1.315 | 0.731 | 0.175 |
| oel | 2.176 | 3.181 | 1.006 | 0.406 | 0.123 |

[一致性图PNG](figures/7604e0f172d94493ae80b31770f6550d_agent12670_score0.05.png) / [PDF](figures/7604e0f172d94493ae80b31770f6550d_agent12670_score0.05.pdf)。

低置信度诊断：红方块对应的OEL下一帧检测没有达到主协议阈值。原生图仍保留0.3默认阈值，因此原生图上可能不可见；三点图只是披露真实低分输出。

该下一帧OEL已保存候选的最高原始分类置信度为0.263；原始分类分数>0.4的已保存候选数为0。仅检查候选池可用性，不将分类分数数组逐项配对到质量重排后的框。

### 59ef51b9976242fea0c592359986d384

GT Agent #15228；下一帧token `69620089860948e38a4921dd4869d24f`；阈值0.05；GT行为moving。

| 方法 | 一致性L2(m) | 预测到人工GT(m) | 下一帧检测到GT(m) | Planning 3s L2(m) | 下一帧检测分数 |
| --- | --- | --- | --- | --- | --- |
| zeroshot | 1.211 | 2.569 | 1.364 | 1.964 | 0.670 |
| planning_only | 8.397 | 7.220 | 1.882 | 1.774 | 0.112 |
| oel | 3.253 | 3.292 | 1.268 | 1.012 | 0.063 |

[一致性图PNG](figures/59ef51b9976242fea0c592359986d384_agent15228_score0.05.png) / [PDF](figures/59ef51b9976242fea0c592359986d384_agent15228_score0.05.pdf)。

该例只支持相对第三组的局部改善，OEL一致性仍差于Zero-shot。不能声称三模型之间一致性越好、规划就必然越好。

低置信度诊断：红方块对应的OEL下一帧检测没有达到主协议阈值。原生图仍保留0.3默认阈值，因此原生图上可能不可见；三点图只是披露真实低分输出。

该下一帧OEL已保存候选的最高原始分类置信度为0.281；原始分类分数>0.4的已保存候选数为0。仅检查候选池可用性，不将分类分数数组逐项配对到质量重排后的框。

### 028a3f3a237e469cb099f6d9c8e7f2f4

GT Agent #6149；下一帧token `d20b00f4db5f46d081ce884d84f39d3e`；阈值0.05；GT行为stationary。

| 方法 | 一致性L2(m) | 预测到人工GT(m) | 下一帧检测到GT(m) | Planning 3s L2(m) | 下一帧检测分数 |
| --- | --- | --- | --- | --- | --- |
| zeroshot | 1.002 | 1.395 | 0.393 | 3.201 | 0.811 |
| planning_only | 2.251 | 1.676 | 0.633 | 4.904 | 0.289 |
| oel | 1.430 | 0.930 | 0.564 | 0.051 | 0.194 |

[一致性图PNG](figures/028a3f3a237e469cb099f6d9c8e7f2f4_agent6149_score0.05.png) / [PDF](figures/028a3f3a237e469cb099f6d9c8e7f2f4_agent6149_score0.05.pdf)。

该例只支持相对第三组的局部改善，OEL一致性仍差于Zero-shot。不能声称三模型之间一致性越好、规划就必然越好。

低置信度诊断：红方块对应的OEL下一帧检测没有达到主协议阈值。原生图仍保留0.3默认阈值，因此原生图上可能不可见；三点图只是披露真实低分输出。

该下一帧OEL已保存候选的最高原始分类置信度为0.255；原始分类分数>0.4的已保存候选数为0。仅检查候选池可用性，不将分类分数数组逐项配对到质量重排后的框。

## 为什么不能把它叫作训练Evo损失的精确复现

- results.pkl没有保存attention权重、Planning原始熵门控信息及全部900个query；无法恢复训练时选出的Top-K规划相关目标。
- 保存的相邻帧是普通连续推理结果；训练get_evo_loss中的下一帧来自临时复制head的独立前向，记忆、训练/评估状态与之不同。
- 训练伪目标阈值用原始分类分数>0.4；本分析关联阈值用质量调整后的scores_3d，二者不能混用。原decoder保存的cls_scores没有随质量排序同步重排，因此不用于逐框精确门控。
- 训练使用允许重复目标的最近邻伪关联，本分析用相同人工GT身份与一对一匹配以保证比较公平；这两种协议回答不同问题。
- 最终检查点的评估一致性并不等于训练时的Evo loss下降。局部正例也不能独立证明一致性变化造成Planning变化。

## 论文中怎样写、还缺什么

目前可以写：在特定样本中，加入Evo的模型相比同Planning监督对照，具有更小的跨帧位置残差、更小的人工GT预测误差和更好的自车规划。应同时披露低置信度条件和总体统计。

若要证明机制，应在相同推理解码设置下，对Evo=0与Evo>0进行多随机种子对照；训练与验证记录熵门控数、Top-K目标、伪目标覆盖率、非空损失比例、未加权Evo残差以及人工GT误差；按相同目标和行为分组关联Planning改善。必要时做“保持其他项不变、破坏时序对应/去掉一致性项”的干预。已有lambda=0/0.5对照支持额外约束可能有帮助，但现有全体一致性结果不支持把完整中介因果链写成已验证事实。

## 复现

```bash
../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/analyze_consistency.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/visualize_consistency.py
../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/report_consistency.py
```

文件：agent_pair_metrics.csv、frame_pair_metrics.csv、statistics.json、display_cases.csv、raw_confidence_availability.csv、native_frame_alignment.csv、figures/、native/、validation_results.json。原生native目录按method保存每个前后帧的bev_gt/bev_pred/cam_pred/combine。分析缓存为节省配额进行了gzip无损压缩，analyze.load通过文件头自动识别；解压后SHA256与原缓存一致，原始results.pkl没有修改。
