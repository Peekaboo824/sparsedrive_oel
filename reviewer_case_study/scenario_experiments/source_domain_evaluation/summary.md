# Source-domain reference 与 Boston Planning 对比

**新增源域柱为 Singapore 训练场景参考，不能称为源域独立 validation/test 结果。** 用户已明确选择此标注方式。原 Boston 三模型逐帧结果保持原值。

## 样本与设置

- 使用源模型权重 `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth`，严格加载全部state_dict，eval模式、原生FP16推理。没有训练、微调或更改权重。
- checkpoint元数据中的训练ann_file：`/root/autodl-tmp/SparseDrive/data/infos/custom_split_v2/nuscenes_boston_sg_split_infos_train.pkl`；该路径对应本地可用的Singapore训练划分。元数据中的val/test为Boston，并非Singapore held-out。
- 已核对nuScenes scene/log元数据：全部可用Singapore共383个scene，均包含于源权重记录的训练划分。无独立Singapore场景可以直接充当源域验证集。
- 实际推理全部15,364帧、383个scene；13,066帧有完整六步未来人工GT参与主评估。Boston原三方法为共同有效的3,159帧、94个scene。两城市帧不配对，各组使用各自有效样本。
- Singapore包括：{"singapore-onenorth": 7308, "singapore-queenstown": 4629, "singapore-hollandvillage": 3427}。
- 同一source checkpoint在Singapore与Boston Zero-shot采用同一corrected decoder：`use_rescore=True, correct_ego_box_offset=True`。原Planning-only/OEL Boston结果采用历史`correct_ego_box_offset=False`，既有解码混杂仍然存在；不能将所有差异归因于适应损失。

## 评价协议

- 轨迹选择沿用原生gt_ego_fut_cmd导航命令，在对应命令下从六个候选模式选择，经collision-aware re-scoring后输出final_planning；源域与既有Zero-shot采用同一协议。
- Avg L2 = (L2_1s + L2_2s + L2_3s)/3，三个时域各取未来前2/4/6点的均值。轨迹沿用原生Planning decoder累计增量与GT当前LiDAR平面米制坐标；不是仅取3s端点，也不是把六点等权平均后改名Avg。
- Avg Collision = (Col_1s + Col_2s + Col_3s)/3，以百分数表示。使用原生PlanningMetric未来人工GT有向框碰撞逻辑，排除同一步GT ego已碰撞的事件。并非“整条轨迹是否发生一次碰撞”的场景频率。
- All为总体聚合；Straight/Curved/Intersection互斥且穷尽。与Boston复用完全相同地图规则：GT当前至六步路径与官方路口多边形相交则Intersection；否则最近CAR车道最多30m局部中心线累计绝对角变率>10°/30m为Curved，其余Straight。使用Singapore的三张官方地图，不沿用Boston地图。
- 源域非路口地图支持较弱（中心线距离>5m或窗口<5m）共215帧；仍分入道路类别，并保留逐帧标记。分类使用GT位置确定评估道路段，不输入模型，也不根据预测/误差挑分类。
- 两项误差条均为按scene聚类bootstrap 1,000次的95% percentile CI；重采样后按帧加权。相邻帧不当作独立样本。不同城市不进行同帧配对检验；All与三个道路子集也不是四个独立检验。

## 实际结果

| Road form | Singapore N | Boston N | Source reference* L2 / Col% | Zero-shot L2 / Col% | Planning-only L2 / Col% | OEL-AD L2 / Col% |
| --- | --- | --- | --- | --- | --- | --- |
| All | 13066 | 3159 | 0.611 / 0.070 | 0.856 / 0.410 | 0.694 / 0.412 | 0.574 / 0.168 |
| Straight | 5279 | 1410 | 0.516 / 0.062 | 0.879 / 0.386 | 0.686 / 0.542 | 0.494 / 0.100 |
| Curved | 1243 | 234 | 0.577 / 0.185 | 0.764 / 2.077 | 0.759 / 1.045 | 0.484 / 0.677 |
| Intersection | 6544 | 1515 | 0.693 / 0.054 | 0.849 / 0.174 | 0.692 / 0.193 | 0.663 / 0.152 |

- **All**：源域训练参考→Boston Zero-shot，Avg L2为0.611→0.856m，Avg Collision为0.070%→0.410%；Boston上OEL为0.574m / 0.168%。
- **Straight**：源域训练参考→Boston Zero-shot，Avg L2为0.516→0.879m，Avg Collision为0.062%→0.386%；Boston上OEL为0.494m / 0.100%。
- **Curved**：源域训练参考→Boston Zero-shot，Avg L2为0.577→0.764m，Avg Collision为0.185%→2.077%；Boston上OEL为0.484m / 0.677%。
- **Intersection**：源域训练参考→Boston Zero-shot，Avg L2为0.693→0.849m，Avg Collision为0.054%→0.174%；Boston上OEL为0.663m / 0.152%。

Boston Zero-shot的分组平均L2最高为Straight，平均碰撞率最高为Curved。应分别描述规划精度与碰撞风险，不能笼统声称某类道路在所有指标上最差。源域参考与Boston各类结果的方向以本表为准；不预设所有道路上都会出现相同退化。
论文图注建议：Scenario-wise planning performance in Singapore (source training-scene reference) and Boston (target validation). The source reference and zero-shot deployment use the same source checkpoint. Average L2 and collision rate follow the project protocol, averaging cumulative 1/2/3-s metrics. Error bars denote 95% scene-cluster bootstrap confidence intervals. Source and target scenes are unpaired; the source reference is not held out.

源域柱回答“模型在训练城市这些道路上表现如何”这一描述性问题。由于源域场景见过训练、目标域场景未见且道路/运动构成不同，城市之间的数值差不能单独估计纯粹的distribution-shift effect，也不能证明“普通场景通常不会失败”。适应效果应主要比较Boston同帧三方法。

## 推理与核验

- 每个scene按真实timestamp递增，包含尾部无完整GT帧的所有输入；场景边界显式reset Detection/Map instance bank和Motion/Planning instance queue。批处理以独立scene占固定batch slot，group内不更换scene；尾部padding预测丢弃。模型为eval，BN使用固定统计。
- 使用项目原生输入pipeline、extract_feat、head和Planning decoder.select/decode；只跳过推理不用的下一帧图像读取，已核对输入张量与原dataset getter完全相同。没有重建网络或手工修改候选轨迹。
- GPU worker batch sizes为[4, 8]；每worker原生decode与select结果完全相等核对[3, 3]次。40帧直接与原生PlanningMetric.update逐点L2/碰撞核对相等；189次与不使用保守圆筛选的原生碰撞核对相等。
- 与先前B=1原生时序推理对照1471帧、37个scene，出现5帧模式差异。FP16 batch形状与时序query选择存在数值敏感性，不称逐位相等。关键数值分位数见[核对JSON](batch_parity_summary.json)。校准帧中出现模式选择差异的5个完整场景（199个推理帧）使用已保存的B=1原生时序结果回退；未依据GT误差方向决定回退。完整批处理结果和回退前后变化均保留。
- 已记录的原始项目源码、权重、标注文件及Boston per_frame_planning.csv的SHA256与评测前manifest核对；原始配置未修改。所有新增/修改文件均位于reviewer_case_study。训练场景参考标签在图例、图下注释、CSV和本报告中均保留。

## 图与数据

- [主图PNG](../figures/experiment1_planning.png) / [矢量PDF](../figures/experiment1_planning.pdf) / [SVG](../figures/experiment1_planning.svg)：每种道路形式四根柱；下方大括号区分SG源域参考与Boston目标域。
- [大图数值标注版PDF](../figures/experiment1_planning_annotated.pdf)：便于查阅各柱均值，紧凑主图不堆叠数值标签。
- [按部署方式分组的替代版PDF](../figures/experiment1_planning_by_deployment.pdf)：横轴四种部署设置、颜色为道路形式，两个大括号直接标出Singapore和Boston。
- [四设置论文表](../manuscript_planning_table_with_source.csv)、[长表与CI](combined_domain_planning.csv)、[源域逐帧指标](source_per_frame_planning.csv)、[源域逐帧道路标签](source_scenario_labels.csv)。
- [评测计划/输入manifest](evaluation_plan.json)、[原生指标核验](source_metric_validation.json)、[完整验证](validation_results.json)。
- 先前图保存在`previous_experiment1_planning.png/.pdf`；原Boston三方法论文CSV仍保留。

## 可复现执行

```bash
bash reviewer_case_study/scenario_experiments/source_domain_evaluation/run_source_evaluation.sh
```

GPU评测按完整scene保存且可恢复；已完成scene会核对签名后跳过。只重画图：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code
../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/source_domain_evaluation/plot_source_comparison.py
```

完整脚本同时生成统计、主图、替代图、报告和输入/结果核验。所有图由CSV实际数值绘制，无人工设定源域柱高度。
