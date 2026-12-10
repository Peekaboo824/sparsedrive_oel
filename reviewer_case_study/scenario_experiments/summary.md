# 道路形式分类：三个场景实验

**新增：四设置 Planning 图与 Singapore 源域实测（训练场景参考）**见[源域对比报告](source_domain_evaluation/summary.md)；[更新主图](figures/experiment1_planning.pdf)。

<!-- ENTROPY_STUDY -->
**新增：Planning entropy 与 regret / selection 的关系**见[熵关联分析](mode_selection/entropy_analysis/summary.md)，包含同token变化、分道路统计及后处理控制。
<!-- END_ENTROPY_STUDY -->

<!-- MODE_SELECTION_STUDY -->
**新增：候选轨迹评分与模式选择实验**见[分道路形式诊断](mode_selection/summary.md)，含候选Oracle、实际选模、固定候选模式交换和碰撞重评分核查。
<!-- END_MODE_SELECTION_STUDY -->

**当前版本统一按道路形式分类，所有图表仅列 All、Straight、Curved、Intersection。All是总体汇总；其余三类互斥且穷尽全部有效样本。**

## 共用数据与分类依据

三模型可靠共同对应3,723帧，其中3,159帧、94个Boston validation场景具有完整未来GT。本次没有增删有效帧，也没有改动逐帧Planning误差或碰撞标记；仅重新分类、汇总和绘图。所有跨模型匹配仍使用可靠sample token，未假设数组索引对应。该验证集为项目自定义Boston 8:2划分。

- **Intersection**：当前至未来六步的人工GT自车全局路径与nuScenes地图中`road_segment.is_intersection=True`的区域相交；停止在该区域内的点同样算路口。这表示评估片段经过的道路形式，不局限于当前瞬时位置。
- **Straight / Curved**：不满足Intersection时，使用当前真实全局位置最近的CAR车道中心线，排除路口connector。按SDK以0.5m间隔离散，截取最多30m的局部弧长窗口，计算地图切向角的绝对变化总量，并除以实际窗口长度归一化到30m。≤10°/30m为Straight，>10°/30m为Curved。
- 三类优先级：Intersection→Curved→Straight。分类不使用车速、自车转向角变化、命令或任何模型预测；静止车辆也使用所在位置的地图几何。阈值在重新汇总各模型分组指标前固定。

地图共有332个路口多边形、1215条CAR车道。距离最近中心线>5m，或可用中心线窗口<5m的非路口样本标记为地图支持较弱，共111帧；按用户要求仍纳入三类。对这部分样本，最近地图车道仅是道路形式近似，详见逐帧距离与窗口长度。另保存[排除弱地图支持样本的敏感性统计](experiment1_map_support_sensitivity.csv)，不能把远处道路近似当作精确车道归属。

[道路几何示例图](figures/scenario_classification_examples.pdf)；[完整分类协议](classification_protocol.json)；[逐帧标签](scenario_labels.csv)。分类为帧级评估片段，同一scene token可出现多个类别。

## 原动作类别如何重新归入道路类别

不是将原动作类别整体合并到某一类，而是逐帧重新读取地图。原Straight/Curved也改用同一套地图规则，以保证定义一致。旧混合版本仅保存在`legacy_mixed_classification/`供追溯。

| 旧类别 | 原帧数 | →Straight | →Curved | →Intersection |
| --- | --- | --- | --- | --- |
| Straight | 902 | 864 | 38 | 0 |
| Curved | 85 | 34 | 51 | 0 |
| Intersection | 1288 | 0 | 0 | 1288 |
| Turning | 152 | 0 | 12 | 140 |
| Stopped | 577 | 419 | 110 | 48 |
| Low-motion | 155 | 93 | 23 | 39 |

[新旧分类汇总CSV](road_reclassification.csv)；[逐帧对应CSV](road_reclassification_frames.csv)。

## 实验1：Scenario-based Planning Evaluation

主指标保持项目原生avg定义：**Avg L2 = (L2_1s + L2_2s + L2_3s)/3**，三个时域分别为前2/4/6点L2均值，再对该类别相同有效帧平均，单位m。**Avg Collision = (Col_1s + Col_2s + Col_3s)/3**，三个时域分别取前2/4/6步碰撞标记均值，主表以百分数表示。

L2使用真实final_planning和累计增量GT。碰撞沿用原项目PlanningMetric的未来人工GT框、Ego尺寸及朝向、多边形相交、排除同一步GT自车已碰撞的事件。名义0.5s的未来六步和所有模型输出均保持原值。1/2/3s指标及六步任意碰撞比例仅保留为补充。

| 道路形式 | 帧数 | Zero Avg L2(m) | P-only Avg L2(m) | OEL Avg L2(m) | Zero Avg Col% | P-only Avg Col% | OEL Avg Col% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3159 | 0.856 | 0.694 | 0.574 | 0.410 | 0.412 | 0.168 |
| Straight | 1410 | 0.879 | 0.686 | 0.494 | 0.386 | 0.542 | 0.100 |
| Curved | 234 | 0.764 | 0.759 | 0.484 | 2.077 | 1.045 | 0.677 |
| Intersection | 1515 | 0.849 | 0.692 | 0.663 | 0.174 | 0.193 | 0.152 |

回答 **When does the source model fail?** 在这套纯道路分类下，Zero-shot平均L2最高的是Straight（0.879m）；平均碰撞率最高的是Curved（2.077%）。这是给定验证集的描述性结果，组内停车/行驶构成、样本相关性也会影响均值，不能单独解释为道路形状的因果作用。

- Straight：Zero-shot→OEL的Avg L2为0.879→0.494m，Avg Collision为0.386%→0.100%。
- Curved：Zero-shot→OEL的Avg L2为0.764→0.484m，Avg Collision为2.077%→0.677%。
- Intersection：Zero-shot→OEL的Avg L2为0.849→0.663m，Avg Collision为0.174%→0.152%。

平均指标按实际帧数加权，因此三个类别加权回All必须与重分类前相同。L2误差条按scene聚类bootstrap1000次；配对增益在同一scene上重采样。不能将分组scene数相加当作总scene数。

[更新后的Planning图](figures/experiment1_planning.pdf) / [PNG](figures/experiment1_planning.png)；[论文主表CSV](manuscript_planning_table.csv)；[完整指标与CI](experiment1_planning_by_scenario.csv)。

## 实验2：Scenario-based Geometric Consistency Evaluation

采用同一套道路标签。所有关联、GT实例身份和几何误差沿用已核验结果，评价三个模型在当前/下一帧均匹配成功的共同GT目标。将最高分Motion模式的首个预测点变换到下一帧LiDAR，比较下一帧模型检测中心；另保留预测/检测对人工GT的误差。下一帧检测是模型输出，不是人工GT。

主协议score≥0.2共有20个共同Agent对、20个共同帧对（Straight15、Curved0、Intersection5）。无共同目标的类别记N/A，不作为零误差。

| 道路形式 | 共同Agent对 | 共同帧对 | 覆盖率% | Zero一致性L2(m) | P-only一致性L2(m) | OEL一致性L2(m) |
| --- | --- | --- | --- | --- | --- | --- |
| All | 20 | 20 | 0.652 | 0.186 | 1.863 | 2.483 |
| Straight | 15 | 15 | 1.098 | 0.024 | 1.849 | 1.841 |
| Curved | 0 | 0 | 0.000 | N/A | N/A | N/A |
| Intersection | 5 | 5 | 0.340 | 0.673 | 1.903 | 4.408 |

**score≥0.05低置信度诊断**另列如下，不能当作主阈值下的检测性能恢复：

| 道路形式 | 共同Agent对 | 共同帧对 | Zero一致性L2(m) | P-only一致性L2(m) | OEL一致性L2(m) | Zero配对Avg L2 | P-only配对Avg L2 | OEL配对Avg L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3547 | 1693 | 0.491 | 2.369 | 2.977 | 0.850 | 0.702 | 0.529 |
| Straight | 1775 | 836 | 0.465 | 2.307 | 3.073 | 0.866 | 0.723 | 0.446 |
| Curved | 198 | 125 | 0.185 | 1.805 | 2.794 | 0.755 | 0.662 | 0.337 |
| Intersection | 1574 | 732 | 0.558 | 2.509 | 2.891 | 0.849 | 0.684 | 0.657 |

回答 **What changes alongside planning improvement?** 低置信度诊断中，OEL相对Planning-only平均一致性改善的道路类别为：无。应以重新归类后的总体结果解释，不能继续沿用旧Turning子组结论。共同Agent一致性与全部验证帧Planning均值分母不同；CSV保存对应共同帧的Avg L2和Avg Collision。相关性或局部正例都不足以证明因果链条。

[更新后的一致性图](figures/experiment2_consistency.pdf) / [PNG](figures/experiment2_consistency.png)；[完整统计](experiment2_consistency_by_scenario.csv)；[逐Agent数据](per_agent_consistency_with_scenario.csv)。

## 实验3：Representative Case Study

案例数值筛选条件保持：Zero-shot Avg L2≥2m、OEL Avg L2≤1m、绝对改善≥1m且相对改善≥50%、OEL无碰撞事件；同一相关GT Agent的一致性和预测对next GT误差均改善≥0.2m。主阈值0.2符合0个，0.05诊断符合3个。道路重分类不改变数值入选条件；优先有实际位移、且与GT路径接近的案例。

- 道路形式：**Intersection**；Scene：scene-0093，scene token `cba3ddd5c3664a43b6a08e586e094900`。
- Sample token：`6e0955c28ecb405b98d91b089761dbbb`；下一帧：`59e6f43c31be472393ee5c8dcc45f9cf`。
- Singapore source→Boston；关键GT目标为car，instance index 5570。
- nuScenes整个scene的原始描述：Turn right, parking lots, cross intersection。

| 方法 | Avg Planning L2(m) | Avg Col% | 一致性L2(m) | 预测对next GT(m) | 检测对next GT(m) | Agent ADE/FDE 3s(m) |
| --- | --- | --- | --- | --- | --- | --- |
| zeroshot | 2.214 | 0.000 | 3.749 | 3.663 | 0.090 | 11.662 / 19.292 |
| planning_only | 0.232 | 0.000 | 3.482 | 1.789 | 1.712 | 9.616 / 17.769 |
| oel | 0.619 | 0.000 | 1.364 | 2.422 | 1.413 | 2.745 / 3.120 |

该帧自车GT执行右转，关键车近似静止。Zero-shot预测该车持续前行，自车规划未跟上GT转弯进度；OEL的关键车预测与自车规划误差同时降低。“右转”是案例动作描述，不再是道路分类。Planning-only在本帧规划更好，不能称此例OEL优于第三组。

**低置信度诊断限制**：OEL关键目标当前/下一帧分数约0.171/0.070，未通过0.2主协议，原生0.3图中可能不显示。诊断图使用真实低分输出并明确标注；人工GT核验7个位置点，最大差异0.01034m。

[代表案例PDF](case_study/6e0955c28ecb405b98d91b089761dbbb/representative_case.pdf) / [PNG](case_study/6e0955c28ecb405b98d91b089761dbbb/representative_case.png)。上排直接复用未修改原生Visualizer的BEV，中排为真实Planning/GT与关键Agent Motion/GT，下排为变换后的预测下一帧位置、下一帧检测和人工GT。

| 方法 | 原生当前图 | 原生下一帧图 |
| --- | --- | --- |
| zeroshot | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/zeroshot/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/zeroshot/combine/2064.jpg) |
| planning_only | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/planning_only/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/planning_only/combine/2064.jpg) |
| oel | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/oel/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/oel/combine/2064.jpg) |

## 复现与核验

完整运行：

```bash
bash reviewer_case_study/scenario_experiments/run_experiments.sh
```

仅重分类并复用已核验逐帧误差：运行evaluate_planning.py --reclassify-roads，然后依次运行evaluate_consistency.py、render_case.py --reuse-native、plot_and_report.py与validate_experiments.py。原生图复用已有结果，代表案例图更新道路标签。

新增代码及输出均位于reviewer_case_study。三个原始results.pkl、项目原配置、模型权重和原生可视化源码均未修改。验证包括全部3159个token守恒、逐帧指标未变、三类加权回All、地图分类复算、新旧对应数量与共同GT身份。

已有实验限制：给定Zero-shot与另两组的历史重评分配置不完全相同；本次分类调整没有消除该混杂。报告为真实给定结果的道路形式分解，不扩展为注意力或内部特征变化的因果结论。

<!-- SOURCE_DOMAIN_REFERENCE -->
## 新增：Singapore 源域训练场景参考

**源域并非独立验证集：源权重已训练过全部383个可用Singapore场景。经用户确认，新增柱明确标为训练场景参考。** 实际推理15,364帧，其中13,066帧有完整未来GT；Boston仍为原3,159帧、94个验证场景。

| Road form | Singapore N | Boston N | Source reference* L2 / Col% | Zero-shot L2 / Col% | Planning-only L2 / Col% | OEL-AD L2 / Col% |
| --- | --- | --- | --- | --- | --- | --- |
| All | 13066 | 3159 | 0.611 / 0.070 | 0.856 / 0.410 | 0.694 / 0.412 | 0.574 / 0.168 |
| Straight | 5279 | 1410 | 0.516 / 0.062 | 0.879 / 0.386 | 0.686 / 0.542 | 0.494 / 0.100 |
| Curved | 1243 | 234 | 0.577 / 0.185 | 0.764 / 2.077 | 0.759 / 1.045 | 0.484 / 0.677 |
| Intersection | 6544 | 1515 | 0.693 / 0.054 | 0.849 / 0.174 | 0.692 / 0.193 | 0.663 / 0.152 |

主图已按科研绘图风格重新生成，包含四设置、源/目标域大括号、两项指标的scene-bootstrap 95%CI和可见的训练场景说明。指标仍为项目定义的Avg。

[新增完整协议与核验](source_domain_evaluation/summary.md)；[四设置CSV](manuscript_planning_table_with_source.csv)；[主图PDF](figures/experiment1_planning.pdf)；[按部署分组的替代图](figures/experiment1_planning_by_deployment.pdf)。

源域与Boston不同帧、训练场景参考与验证场景属性不同；不能把二者差值当作纯粹的跨域因果效应。既有三模型解码设置差异仍在完整报告中披露。
<!-- END_SOURCE_DOMAIN_REFERENCE -->
