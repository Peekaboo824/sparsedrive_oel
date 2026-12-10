# 三个场景实验：实际结果

**本报告仅包含用户指定的三项实验：分场景Planning、分场景几何一致性、一个代表案例。全部基于给定三份结果和真实nuScenes GT；未修改源码、权重或原结果。**

## 共用数据与场景定义

三模型可靠共同对应3,723帧，按原评估剔除不完整未来GT后保留3,159帧、94个Boston validation场景。所有跨模型对应来自既有独立几何指纹恢复的sample token，不假设数组索引。该验证集是项目自定义Boston 8:2划分。

- Straight：GT未来六个名义0.5s步的总路程≥3m，真实车身航向最大变化≤10°。
- Curved：路程≥3m，航向变化>10°且<30°。
- Turning：路程≥3m，航向变化≥30°。
- Intersection标签：当前到未来六步的真实Ego全局路径与nuScenes地图road_segment.is_intersection=True的Polygon相交。不是靠scene描述或预测轨迹猜测，也不任意把路口附近都算入。
- Stopped：路程<0.5m；Low-motion：0.5–3m。

互斥主分类优先级为Stopped→Low-motion→Turning→Intersection→Curved→Straight。因此主表Intersection是移动、非Turning的路口路径，Straight/Curved是路口外对应几何。另保存可重叠的独立标签附表：Intersection与Turning/Curved/Straight可以同时为真，避免丢失交叉语义。这里scenario是帧级未来六步片段，同一scene token可出现多个类别，scene数不能跨组相加。类别均为可复现的操作性定义，不冒称官方nuScenes场景标签。阈值在计算模型分组统计前固定。

原项目“3秒”定义是未来6个名义0.5秒点；部分真实时间戳有约0.4秒等抖动，Planning保持原六步协议，scenario_labels.csv另记实际未来时长。跨帧一致性继续要求0.4<dt<0.6秒，避免明显时间错配。

[GT/map分类示例图](figures/scenario_classification_examples.pdf)

## 实验1：Scenario-based Planning Evaluation

本报告主表、图、配对统计与案例筛选统一使用原项目planning_eval的avg列。先求1s/2s/3s累计均值：L2_h = mean(e_1,…,e_2h)，再求 **Avg L2 = (L2_1s + L2_2s + L2_3s)/3**；最终对该组相同有效帧平均，单位m。e来自final_planning与增量GT累计后的逐点二维距离。**Avg Collision = (Col_1s + Col_2s + Col_3s)/3**；Col_h为前2h步碰撞标记的均值，主表乘100以百分数表示。此定义按原项目对三个时域等权平均；不能直接用前六点均值替代。

碰撞使用原项目PlanningMetric：原自车尺寸、朝向估计、0.5m框偏移、未来人工GT障碍物与Polygon相交，并排除同一步GT自车已碰撞的事件。1/2/3s累计指标、3s终点误差和六步任意碰撞帧比例保留在CSV作为补充。未来GT按原get_ann_info获取，不使用预测框当碰撞GT。

| 场景 | 帧数 | Zero Avg L2(m) | P-only Avg L2(m) | OEL Avg L2(m) | Zero Avg Col% | P-only Avg Col% | OEL Avg Col% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3159 | 0.856 | 0.694 | 0.574 | 0.410 | 0.412 | 0.168 |
| Straight | 902 | 0.905 | 0.715 | 0.706 | 0.151 | 0.160 | 0.151 |
| Curved | 85 | 0.889 | 0.893 | 0.914 | 1.863 | 1.863 | 0.915 |
| Intersection | 1288 | 0.835 | 0.707 | 0.686 | 0.138 | 0.203 | 0.155 |
| Turning | 152 | 0.887 | 0.693 | 0.622 | 0.000 | 0.037 | 0.073 |
| Stopped | 577 | 0.738 | 0.587 | 0.047 | 1.334 | 1.107 | 0.111 |
| Low-motion | 155 | 1.136 | 0.758 | 0.602 | 0.341 | 0.591 | 0.269 |

回答 **When does the source model fail?** 按Avg L2，Zero-shot在Low-motion最高（1.136m），Straight次之（0.905m）；以Avg L2≥2m定义的退化比例，Low-motion为9.03%、Stopped为3.99%。路口外Curved的Avg Collision为1.863%，高于Straight的0.151%；对应六步任意碰撞帧比例分别为10.588%和0.776%。Curved只有85帧，必须结合scene数与CI解释，不能把样本相关性当作普遍道路规律。

OEL总体Avg L2和Avg Collision均改善，但各场景结果并不一致。Curved的Avg L2由0.889变为0.914m，尽管Avg Collision降低；Straight的Avg Collision与Zero-shot相同，Intersection和Turning略高。Turning中Zero-shot该批样本未出现碰撞，不能宣称该类碰撞改善。L2与Collision分别报告。

[实验1图](figures/experiment1_planning.pdf)；[主表CSV](manuscript_planning_table.csv)；[完整原始/独立标签统计](experiment1_planning_by_scenario.csv)。L2 CI按scene聚类bootstrap1000次，配对增益也按相同scene重采样。

## 实验2：Scenario-based Geometric Consistency Evaluation

采用完全相同的场景标签。对当前及下一帧分别按同类、score阈值、中心<2m一对一greedy关联人工GT；利用GT instance身份连接两帧，并只评价三个模型两帧都有效的共同目标。选最高分Motion模式第一步，将当前预测位置按真实位姿变换到下一帧LiDAR坐标，与下一帧模型检测中心比较。保存L2及实际Evo形式的逐坐标L1，同时保留预测/检测到人工GT的误差；下一帧检测不是人工真值。

主置信协议score≥0.2只有20个共同Agent样本对、20个帧对：Intersection5、Stopped15，其他主类别无有效共同样本，记N/A而非0。主协议总体一致性L2为Zero-shot 0.186、Planning-only 1.863、OEL 2.483m。覆盖率不足不能宣称其代表全部样本。

为展示分场景覆盖，另报告**score≥0.05的低置信度诊断**，独立标注，不能当作检测性能恢复：

| 场景 | 共同Agent对 | 共同帧对 | Zero一致性L2 | P-only一致性L2 | OEL一致性L2 | Zero配对Avg L2 | P-only配对Avg L2 | OEL配对Avg L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3547 | 1693 | 0.491 | 2.369 | 2.977 | 0.850 | 0.702 | 0.529 |
| Straight | 965 | 452 | 0.575 | 2.856 | 3.405 | 0.912 | 0.704 | 0.717 |
| Curved | 81 | 37 | 0.382 | 2.134 | 2.458 | 0.888 | 0.802 | 0.886 |
| Intersection | 1303 | 594 | 0.569 | 2.600 | 3.015 | 0.836 | 0.715 | 0.699 |
| Turning | 90 | 62 | 0.553 | 2.531 | 2.394 | 0.817 | 0.720 | 0.640 |
| Stopped | 860 | 439 | 0.295 | 1.618 | 2.622 | 0.773 | 0.670 | 0.054 |
| Low-motion | 248 | 109 | 0.445 | 1.880 | 2.722 | 0.990 | 0.700 | 0.553 |

回答 **What changes alongside planning improvement?** 现有结果显示规划收益与几何一致性并非在所有类别同步改善。低置信度Turning共同子集中，OEL相对Planning-only一致性L2略降（2.531→2.394m），配对Avg Planning L2也下降（0.720→0.640m）；其余主类别OEL平均一致性未优于Planning-only。相对Zero-shot，各主类别OEL平均一致性也未显示更优。应报告这一实际结果，不能用个例替代总体。

这里一致性以共同Agent样本对平均，Planning使用同一Avg L2定义并以对应共同帧平均，Avg Collision采用同样的时域平均；CSV同时保存帧均一致性、目标数、GT误差和覆盖率。实验1是全部有效帧，不能把它与实验2子集均值当作完全相同分母。相关系数仅描述共变，不作为因果证明。

[实验2图](figures/experiment2_consistency.pdf)；[完整统计CSV](experiment2_consistency_by_scenario.csv)；[逐Agent数据](per_agent_consistency_with_scenario.csv)。

## 实验3：Representative Case Study

筛选标准：统一按Avg L2，Zero-shot Avg L2≥2m，OEL Avg L2≤1m，绝对改善≥1m且相对改善≥50%，OEL按原协议3秒无碰撞事件；同一相关GT Agent的一致性与下一帧预测GT误差均相对Zero-shot改善≥0.2m。优先行驶/Turning、几何上靠近GT路径的目标，以及同时相对第三组一致性改善。主协议0.2符合0个；0.05低置信诊断符合3个，选下列Turning案例。2/1m等数值阈值保持原值，按Avg指标重新筛选；没有为保留案例降低阈值。

- Scene：scene-0093；scene token `cba3ddd5c3664a43b6a08e586e094900`。
- Sample token：`6e0955c28ecb405b98d91b089761dbbb`；下一帧：`59e6f43c31be472393ee5c8dcc45f9cf`。
- 迁移：Singapore source→Boston；主分类Turning。GT目标是car，instance index 5570。
- Scene原始描述（描述整个片段，不保证每个事件都在本帧）：Turn right, parking lots, cross intersection。

| 方法 | Avg Planning L2(m) | Avg Col% | 跨帧一致性L2 | 预测到next GT | 检测到next GT | Agent ADE/FDE 3s |
| --- | --- | --- | --- | --- | --- | --- |
| zeroshot | 2.214 | 0.000 | 3.749 | 3.663 | 0.090 | 11.662 / 19.292 |
| planning_only | 0.232 | 0.000 | 3.482 | 1.789 | 1.712 | 9.616 / 17.769 |
| oel | 0.619 | 0.000 | 1.364 | 2.422 | 1.413 | 2.745 / 3.120 |

该帧GT自车在3秒内右转，关键车辆同期仅移动约0.392m。Zero-shot对该车辆预测出明显的持续前行，而自车轨迹未跟上GT的转弯进度；OEL的该目标长时域预测误差和自车Planning误差同时下降。该例满足Zero-shot明显轨迹退化、OEL按预定阈值成功，并且同一目标的一致性与预测GT误差相对Zero-shot下降。它只是局部直观例证。Planning-only在本帧Avg Planning L2更低，因此本例不证明OEL每一帧都优于第三组；总体三模型比较见实验1。

**必须标注低置信度**：OEL关键目标当前/下一帧分数约0.171/0.070，未通过0.2主协议，原生0.3图中可能不显示。分析图据真实输出添加明确标注的低分诊断；没有人工改变轨迹或GT。人工GT核验7个当前/未来位置点，最大converter与人工标注差异0.01034m。

[代表案例完整PDF](case_study/6e0955c28ecb405b98d91b089761dbbb/representative_case.pdf) / [PNG](case_study/6e0955c28ecb405b98d91b089761dbbb/representative_case.png)。上排是未修改原生Visualizer的BEV，中排为最终Planning与GT、关键Agent最高分预测与人工GT，下排为下一帧预测点、模型检测中心和人工GT。不同方法的坐标范围及时间跨度一致。

| 方法 | 原生当前图 | 原生下一帧图 |
| --- | --- | --- |
| zeroshot | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/zeroshot/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/zeroshot/combine/2064.jpg) |
| planning_only | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/planning_only/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/planning_only/combine/2064.jpg) |
| oel | [当前帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/oel/combine/2063.jpg) | [下一帧](case_study/6e0955c28ecb405b98d91b089761dbbb/native/oel/combine/2064.jpg) |

## 复现与核验

```bash
bash reviewer_case_study/scenario_experiments/run_experiments.sh
```

仅刷新已有逐帧结果的Avg汇总（不重复碰撞计算）：先运行evaluate_planning.py --refresh-averages，再运行evaluate_consistency.py、render_case.py --reuse-native、plot_and_report.py与validate_experiments.py。--reuse-native复用已生成且源码哈希一致的原生图，更新诊断图上的Avg指标。

三个原始results.pkl、原配置/权重和项目源码保持不变。新增产物只在scenario_experiments目录；重用既有token身份审计和一致性逐Agent数值。碰撞计算使用数学上保守的外接圆预筛加原Polygon相交，属于精确加速；已与不预筛的原生函数及PlanningMetric.update抽样核对完全一致。

注意：三模型仍使用用户给定的已有结果；Zero-shot与另外两组的历史重评分配置不完全相同，这一已有实验限制没有通过后处理伪造消除。报告为给定结果的真实场景分解，不额外扩展为完整因果机制结论。
