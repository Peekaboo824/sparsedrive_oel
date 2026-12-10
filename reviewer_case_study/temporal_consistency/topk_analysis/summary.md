# Attention Top-K 时序一致性：真实检查点重推理

**本实验按训练配置固定K=10，检验OEL-AD在规划关注Agent上的跨帧几何一致性是否改善。K=1/5/20为预设敏感性分析，K、匹配阈值和目标规则在OEL新推理结果产生前固定。**

- score≥0.2：固定K=10、共同GT目标Top-K并集上，最低平均一致性误差为 **Zero-shot**。该结果不支持OEL-AD在此协议下时序一致性最好。
- score≥0.05：固定K=10、共同GT目标Top-K并集上，最低平均一致性误差为 **Zero-shot**。该结果不支持OEL-AD在此协议下时序一致性最好。

## 样本与实现

- 三个真实检查点各重新推理Boston全部3,727帧、94个scene，共11,181个模型-帧。沿用原可靠sample token及完整ego GT资格，得到3,066个相邻帧对。原results.pkl、CSV与模型权重均未修改，新结果独立保存。
- 使用同一份已保存OEL架构及测试pipeline加载三个检查点，strict=True；原生FP16、eval模式、不更新参数。相同batch size=8、相同scene分组、独立slot按时间顺序推理，组间显式清空时序缓存。为减少跨模型设置混杂，Attention诊断不经过Planning collision rescore；该后处理也不会反馈改变Attention。
- 当前MotionPlanningHead先按检测原始类别置信度取50个Query，再取最后一个gnn层的Ego→Agent Attention。分别调用原生torch.topk提取K=1/5/10/20，K=10为主协议；不是按距离Top-K，也不是直接按检测置信度取10个。保存全部900个Query的位置、预测首点、标签和置信度，以及Attention池与精确Top-K Query索引。
- 保存结果原先不含Attention，不能把现有CSV的几何最近Agent冒充训练Top-K。本次Attention与Motion/Detection来自同一次新前向，未混用历史Query索引。下一帧为连续eval推理，不是训练时临时复制head生成的分支。
- 首批数据已与原dataset输入逐项相等核对，并与原生Detection和Motion decoder按Query映射核对框、质量调整分数、类别与最高分Motion模式首点。逐帧GT身份、几何残差及完整性另见验证结果。FP16推理具有数值敏感性，本批结果作为新实验，不声称与历史results.pkl逐位一致。

## 指标与公平目标集合

1. 相邻帧同scene、0.4<dt<0.6s。GT需有LiDAR点并处于nuScenes类别距离范围，排除barrier/traffic cone，首个未来点有效。使用质量调整分数≥0.2（主协议）和≥0.05（低置信度诊断）分别做同类别、置信度降序、中心距离严格<2m的一对一GT关联。通过相同GT instance身份跨帧、跨模型对应。
2. **主比较：Top-K并集∩共同GT目标。** 在三模型两帧都匹配成功的GT集合内，保留至少被一个模型选入Top-K的目标；三个模型评价同一批GT Agent。未要求同一Query索引，也没有事后挑“OEL更一致”的Agent。
3. **固定源模型Top-K**与**三模型Top-K交集**作为预设补充，仍在相同共同GT身份上比较；**各自Top-K**因目标集合不同，只作描述，不能凭均值宣称模型更优。All-common控制报告不加Attention筛选的新推理基准。
4. 每Agent取最高Motion Score模式的第一个未来点；在当前LiDAR平面位置补z=0，用真实LiDAR→Global→下一帧LiDAR变换，再与对应下一帧检测中心计算L2及逐坐标mean L1。同时报告预测点→下一帧人工GT、下一帧检测→人工GT，防止两个错误估计互相一致。
5. 主均值按Agent-帧对加权；补充表先逐帧平均再对帧等权。95%CI按scene聚类bootstrap1,000次、seed=0。未匹配目标计入覆盖率损失，不填零误差。样本对不是独立Agent总数，CSV另列独立GT身份数量。

## 固定K=10主结果

| 分数阈值 | 方法 | 共同Agent样本对 | 帧对 | 一致性L2(m) | 一致性L1(m) | Prediction→GT(m) | Next detection→GT(m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | Zero-shot | 18 | 18 | 0.268 | 0.147 | 0.618 | 0.421 |
| 0.2 | Planning-only | 18 | 18 | 1.863 | 1.070 | 1.677 | 0.844 |
| 0.2 | OEL-AD | 18 | 18 | 2.573 | 1.441 | 1.890 | 1.096 |
| 0.05 | Zero-shot | 1862 | 1273 | 0.449 | 0.263 | 0.783 | 0.692 |
| 0.05 | Planning-only | 1862 | 1273 | 2.370 | 1.428 | 2.549 | 1.125 |
| 0.05 | OEL-AD | 1862 | 1273 | 3.359 | 1.907 | 3.537 | 1.213 |

该表的三个模型在每个阈值内使用完全相同目标。不同阈值改变有效目标集合，不能将两行阈值之间的差值解释为模型改善。本次Top-K分析仍未获得OEL-AD整体几何一致性改善的证据。

## 各自Top-10与匹配覆盖率

| 阈值 | 方法 | 共同集合内自选样本对 | 自选一致性L2(m) | 本模型Top-10有效GT样本对 | 本模型Top-10 GT覆盖率% |
| --- | --- | --- | --- | --- | --- |
| 0.2 | Zero-shot | 18 | 0.268 | 9939 | 32.42 |
| 0.2 | Planning-only | 6 | 1.783 | 1047 | 3.41 |
| 0.2 | OEL-AD | 0 | N/A | 24 | 0.08 |
| 0.05 | Zero-shot | 1580 | 0.374 | 11008 | 35.90 |
| 0.05 | Planning-only | 838 | 1.799 | 2275 | 7.42 |
| 0.05 | OEL-AD | 558 | 3.502 | 1174 | 3.83 |

自选均值的Agent集合可能不同；本模型有效GT样本对数量在要求其他模型也匹配之前统计。覆盖率分母为10×3,066，不是GT Recall。共同目标筛选仍有条件选择偏差，不能代表未检测Agent的全体一致性。

## 训练式伪匹配诊断

| 方法 | 熵门控帧对 | 下一帧高分目标可用帧 | 使用的Agent样本对 | 占名义Top-10比例% | 条件逐帧L1(m) |
| --- | --- | --- | --- | --- | --- |
| Zero-shot | 3066 | 3066 | 18855 | 61.50 | 0.254 |
| Planning-only | 3066 | 1774 | 4466 | 14.57 | 0.673 |
| OEL-AD | 3066 | 80 | 106 | 0.35 | 0.713 |

此诊断使用训练配置的entropy>0.2、下一帧原始分类置信度>0.4、距离<2m的最近邻伪匹配，允许重复伪目标。它使用连续eval下一帧，未复现训练临时head分支，因此不是精确Evo loss。残差本身被<2m门控截断、三个方法目标集合不同；低均值伴随极低覆盖或无匹配不能当作一致性最好。无匹配记N/A，绝不把原生空损失的零张量当成零误差。

## 图、数据与复现

- [固定Top-10一致性、人工GT误差与覆盖率](figures/top10_consistency_and_coverage.pdf) / [PNG](figures/top10_consistency_and_coverage.png)。
- [完整K敏感性](figures/K_sensitivity_common_union.pdf)；[四类道路Top-10结果](figures/top10_by_road.pdf)；[伪匹配条件误差与覆盖](figures/conditional_pseudo_matching.pdf)。
- [全部协议均值和CI](summary_by_protocol.csv)、[逐帧等权补充](frame_weighted_summary.csv)、[同Agent配对增益与胜率](paired_comparisons.csv)、[自选Top-K可用性](own_topk_availability.csv)。
- [共同GT Agent逐项数据](common_agent_metrics.csv)、[逐帧覆盖](frame_coverage.csv)、[伪匹配逐帧指标](training_style_frame_metrics.csv)、[伪匹配汇总](training_style_summary.csv)。
- [预设协议和输入SHA256](protocol.json)、[验证结果](validation_results.json)。原始Attention/Query/首点结果在`inference/{method}/{scene_token}.npz`，所有新代码均在本目录。
- 可复现执行：`bash reviewer_case_study/temporal_consistency/topk_analysis/run.sh`。已有完整scene在签名核对后复用。仅重汇总/绘图：运行本目录`summarize_topk.py`、`plot_and_report.py`、`validate_topk.py`。
