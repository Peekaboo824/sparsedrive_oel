# IEEE TMC OEL-AD：真实失败案例筛选与可视化分析

**最新结果：按要求完成的三个场景实验**请查看 [Scenario-based Evaluation 与 Representative Case Study](scenario_experiments/summary.md)，当前主表及图统一按道路形式列出All、Straight、Curved、Intersection，并采用原项目1/2/3s累计指标的平均值（Avg L2 / Avg Collision）；原动作类别已逐帧按地图重新归类。

**新增中间机制审计：**见 [梯度路径、规划模式干预与证据边界](mechanism_audit/README.md)。当前不能把注意力变化作为既定原因；已验证部分案例的收益与模式选择/重评分有关，其他案例体现候选回归变化。

**新增跨帧一致性验证：**见 [一致性诊断报告与原生前后帧图](temporal_consistency/README.md)。含4组真实案例、共同GT目标统计及总体负结果；局部低置信度正例不作为完整因果证明。

**按后续要求新增的原生可视化：**已直接执行 tools/visualization/visualize.py 的原始 Visualizer，为8个案例、3个模型生成24套原生结果。请优先查看 [原生结果索引](native_visualizations/README.md) 和 [三模型原生拼接图](native_visualizations/comparisons/)。先前 visualizations/ 中的独立分析图保留作为定量标注补充。原生显示阈值0.3、BEV top-3 与分析图不同，详见原生索引。

**实测结论：三模型可靠共同对应 3,723 帧，其中 3,159 帧具有完整 3 秒 GT；宽筛 144 帧，严格 Planning 初筛 31 帧。局部关键 Agent 预测改善案例只有 1 帧，检测 + 预测 + 规划均显著改善案例为 0。输出 8 个不同场景的展示备选，不能将其表述为 8 个完整因果链成功案例。**

最有用的 scene-0100 案例呈现“静止前车被预测为前行、自车也错误前行；OEL 的关键前车预测与自车停车规划更接近 GT”。但同帧另一共同目标的预测变差，且整体检测召回明显下降。因此该案例只支持局部相关性，不证明全局 Perception/Prediction 改善或其对 Planning 的因果作用。

## 1. 输入、实验语义与数据划分

| 名称 | 原始结果文件 |
| --- | --- |
| zeroshot | /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/zeroshot_singapore_stage2/eval_boston_20261031_102036_899202993/results.pkl |
| planning_only | /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/e2e_without_detection_and_prediction_gt/results.pkl |
| oel | /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/oel_tr2.0_boston_8_2/results.pkl |

三份 pkl 均为长度 3,727 的 list，每项只有 `img_bbox`，没有 sample token / scene token / timestamp / GT。Detection 为 boxes_3d[300,10]、scores_3d[300]、labels_3d[300]、instance_ids[300]；Motion 为 trajs_3d[300,6,12,2] 与 trajs_score[300,6]；Planning 为 planning[3,6,6,2]、planning_score[3,6]、final_planning[6,2]。另有历史锚点、Map 输出。完整字段见 structure_inspection.json。instance_ids 是模型内跟踪 ID，不能跨模型直接关联。

检查点内嵌配置与真实 annotation 文件核验：

| 划分 | 样本 | 场景 | 位置 |
| --- | --- | --- | --- |
| source_train | 15364 | 383 | singapore-onenorth, singapore-queenstown, singapore-hollandvillage |
| source_validation | 18785 | 467 | boston-seaport |
| boston_train | 15058 | 373 | boston-seaport |
| boston_validation | 3727 | 94 | boston-seaport |

源模型训练集全部位于 Singapore，且与 Boston validation token 交集为 0；Boston adaptation train 与 validation token 交集也为 0。Boston validation 是项目自定义 8:2 的 94 个完整场景，不是 nuScenes 官方完整 validation。三个保存配置/推理入口都指向这一 Boston validation。与原始 sample/scene/log 表核验，所有 annotation token、scene、timestamp、location 一致。源检查点的历史 validation 含整个 Boston（18,785 帧，包含此 3,727 帧），因此本次只能确认源训练无 Boston 样本，不能据此声称 Boston 从未用于历史验证/模型选择。

**第三组实际设置：** source Stage2 checkpoint 初始化、Boston 训练，evo_cfg.loss_weight=0.0；实际训练日志包含 Map GT 损失与 Ego Planning GT 损失，没有 Detection GT / Motion GT / Dense Depth 损失。OEL 对应 evo_cfg.loss_weight=0.5，保留同类 Map/Planning 监督并增加 Evo。保存配置仅此 loss_weight 一处差异。参数逐项哈希比较显示第三组 backbone、neck、detection head 和 motion/planning head 均相对 source 发生变化；它并非冻结感知/预测、只更新规划头。本文图中用 “Planning + Map adaptation (Evo=0)” 表示，CSV 保留 planning_only 作为用户给定别名。GT 目标关联也会被 Motion loss 计算使用，即便损失未汇入优化；不能称为完全不读取 Detection/Motion GT。

**解码混杂：** Zero-shot 推理入口使用 sparsedrive_small_stage2_zeroshot_rescore_fixed.py，correct_ego_box_offset=True；OEL/第三组保存配置未设置此项，默认 False（旧碰撞重评分）。三个模型都使用 final_planning，未替换轨迹。本次分析保持给定结果，不能把差异全部归因于 adaptation；正式消融应统一重评分设置重新推理。历史实验当时执行代码未完整快照，训练日志优先于当前已修改代码的注释。

## 2. 样本身份、GT、坐标与指标

不按三份数组相同下标假设帧对应。利用 ego_anchor_queue 中历史非训练自车锚点的位置和朝向，依据 annotation 的 lidar2ego、ego2global 位姿，逐帧复现原 anchor_projection 的 float32 投影，形成最多 3 帧历史几何指纹；在全部 GT 帧中最近邻检索，并要求唯一匹配。阈值为最近距离 < 1e-4、次近距离 > max(20×最近距离, 1e-5)。距离混合位置与 sin/cos 朝向的数值残差，不是纯米制误差。最大通过残差 0.00006210。最终恢复 token 后对三模型作 token join。完整最近/次近残差、GT index、原始 result index 均保存在 identity_audit.csv；没有用预测框接近 GT 或 Planning 误差反推身份。

| 模型 | 总条目 | 独立几何唯一识别 | 无历史可识别 |
| --- | --- | --- | --- |
| zeroshot | 3727 | 3726 | 1 |
| planning_only | 3727 | 3723 | 4 |
| oel | 3727 | 3723 | 4 |

OEL/第三组无法识别的原始 result index 为 0、1031、1864、2813；Zero-shot 为 0。它们是没有历史几何的条目，未用下标补 token。三者共同可靠识别 3,723 帧；564 帧未来 GT 不完整，按原 planning_eval 整帧剔除，保留 3,159 帧。故“同一 Boston validation”的结论来自保存配置、nuScenes metadata 和 3,723 帧独立几何核验；不能声称剩余 4 帧已有逐 token 证明。所有结果分布使用这一共同有效集，不将少量未匹配帧伪装成已验证。

GT 从 custom_split_boston annotation 的人工标注派生字段取得。Detection GT 按 dataset 默认 num_lidar_pts>0 过滤；Motion GT 为原始 nuScenes annotation 未来中心派生的增量位移。原 converter 中 Ego GT 同样是增量位移。坐标均为当前帧 LiDAR 坐标系，单位米；0.5 秒一个点，Ego 6 点=3 秒、Motion 12 点=6 秒。本次统一 Agent 前 6 点=3 秒，不跨时间坐标系直接比较。GT 作一次 cumsum；final_planning 已累计，trajs_3d 已在 Motion decoder 内 cumsum 并加检测中心，不能再次累计。

本脚本通过 AST 读取原 PlanningMetric.compute_L2 原函数计算每个时间点二维 L2；其原实现对 x 同时取反不影响 L2，因此与直接原坐标差完全等价。本报告主 L2=前六点平均；1/2/3 秒列分别为前 2/4/6 点平均，endpoint_* 列另给相应末端误差。official_avg_*=(1s累计平均+2s累计平均+3s累计平均)/3，与项目最终汇总指标一致，但不同于单独的3秒平均。只做离线几何 L2 分析，未重新计算碰撞率、闭环成功率或安全结论。

对 8 个展示案例进一步读取原始 nuScenes sample_annotation.json：验证 373 个当前 GT agent、2196 个未来位置点，当前中心最大差异 8.01e-13 m，未来点最大差异 0.04044 m。此细微未来差异来自 converter 的二维轨迹/姿态处理；报告指标严格使用项目 converter GT。不是模型伪标签。详见 gt_manual_annotation_verification.csv。

## 3. 全部共同有效样本的 Planning 分布与筛选

| 模型 | n | 3s L2均值 | 中位数 | P80 | P90 | P95 | 原协议official_avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zeroshot | 3159 | 1.3580 | 1.1948 | 2.0806 | 2.6074 | 3.1215 | 0.8559 |
| planning_only | 3159 | 1.1040 | 0.8756 | 1.7912 | 2.4658 | 2.9039 | 0.6942 |
| oel | 3159 | 0.8920 | 0.7006 | 1.5176 | 2.0310 | 2.4938 | 0.5740 |

初始宽筛：Zero-shot ≥ P80=2.080565 m，OEL ≤ P30=0.343369 m，改善≥1 m、相对改善≥50%，得到 144 帧，全部保留于 planning_broad_screen.csv。为突出明显失败并形成可逐例核查的候选集，采用更严格的 Zero-shot ≥ P90=2.607385 m、OEL ≤ P30、绝对改善≥3 m、相对改善≥50%，得到 **31 帧、8 个场景**。这是依据已观察分布进行的探索性选择，不是预注册的无偏假设检验，也没有为凑正例而放宽标准。完整阈值网格见 planning_threshold_sensitivity.csv。

最终八个场景均以停车/近停车 GT 为主，不能将这些案例外推到所有道路类型、转弯或所有跨城失败机制。GT 轨迹总长<0.5 m定义stationary，0.5–3 m定义creeping，其余moving。分组不是交通语义标注；scene description 描述整个片段，并不保证列出的每个事件都出现在选中帧。

| GT行为 | 样本 | Zero-shot L2 | 第三组 L2 | OEL L2 | OEL优于Zero比例 |
| --- | --- | --- | --- | --- | --- |
| stationary | 577 | 1.246 | 1.071 | 0.072 | 97.2% |
| creeping | 155 | 1.807 | 1.241 | 0.990 | 70.3% |
| moving | 2427 | 1.356 | 1.103 | 1.081 | 63.5% |

## 4. Detection / Prediction 协议与真实限制

主置信度阈值 0.2 来自保存配置 motion_threshhold=0.2（现有 BEV 默认 0.3，本文图统一显式使用0.2）。按 nuScenes 的置信度降序、同类、最近二维中心<2 m、一对一 greedy 关联，同一 GT annotation/instance index 贯穿三个模型。类别严格使用保存配置的 class_names，不按 query index 或不同模型的 instance_ids 匹配。GT 使用 dataset 的 LiDAR点>0，再统一使用类别范围（车辆50m，自行车/摩托/行人40m，barrier/cone30m）；范围按当前 LiDAR 中心距离算，是明确的 case-study 诊断，并非完整 nuScenes AP。没有实现官方额外的 bike-rack 等过滤，不将结果冒称官方 mAP/mATE。

Agent 主指标为最高 trajs_score 模式的 ADE/FDE；模式选择不看 GT。另存 minADE/minFDE（各自 oracle 最小值，可能对应不同模式），不将 oracle 指标冒充部署模式性能。只评价未来前6点全部有效且非 barrier/cone 的目标，记录各模型独立匹配数、共同匹配数、共同有效轨迹数与相同GT集合上的误差。aligned_ADE 将起点平移到GT中心，仅诊断运动位移误差，不能替代包含检测误差的实际预测。几何相关性定义：未来同步最近自车距离≤15m，或到GT自车路径距离≤8m；只是可审计的邻近代理，不是网络attention/因果证明。

二筛规则：相关共同GT目标 Zero-shot top1 ADE≥1m、OEL ADE绝对改善≥0.5m且相对改善≥30%，或30m内漏检被OEL恢复；更强的联合证据还要求同目标检测中心改善≥0.3m且aligned_ADE改善≥0.3m。31候选中二筛通过 **1帧**，强联合通过 **0帧**。只有6条GT-agent帧轨迹能在Zero-shot/OEL中同时匹配且有完整未来，这6条也都在第三组匹配成功；共36个时间点/模型。其余候选不通过时不赋予漏检目标虚构的ADE。

| 模型 | 阈值 | GT总数 | 匹配TP | 预测数 | 微平均Recall | 条件中心误差 | 无预测帧数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zeroshot | 0.2 | 98935 | 43905 | 74037 | 0.444 | 0.713 | 0 |
| planning_only | 0.2 | 98935 | 7597 | 45535 | 0.077 | 1.129 | 806 |
| oel | 0.2 | 98935 | 373 | 3128 | 0.004 | 1.126 | 2409 |

上述全体共同有效帧的匹配诊断表明，较好的 Ego Planning 没有自动带来较好的 Perception。0.05/0.1/0.2/0.3完整阈值结果见 detection_whole_set.csv。低置信度框仍保留于独立缓存用于敏感性分析，没有删除不利结果。条件中心误差仅对检出目标取均值，目标数变化时不可单独据此判断模型更好；公平共同集合指标另见ranking CSV。

## 5. 八个不同场景的展示备选

| 编号/scene | Sample token | Zero-shot L2 | 第三组 L2 | OEL L2 | 改善 | 证据 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / scene-0100 | 028a3f3a237e469cb099f6d9c8e7f2f4 | 3.201 | 4.904 | 0.051 | 3.150 | 单个关键目标预测改善；整体不改善 |
| 2 / scene-0226 | 06b8c39139b44645974c4441eb10cbbf | 5.201 | 2.181 | 0.025 | 5.176 | 仅规划改善 |
| 3 / scene-0233 | 0cd2d88a6ca34d5bbde873505e9043f4 | 3.786 | 1.532 | 0.002 | 3.783 | 仅规划改善 |
| 4 / scene-0234 | 3481dbfd65864925b4a4b2d6b7256d44 | 3.719 | 3.864 | 0.005 | 3.714 | 仅规划改善 |
| 5 / scene-0219 | d71fcb840b2e4dfea958cc4a7eb69a6e | 3.566 | 2.354 | 0.112 | 3.453 | 仅规划改善 |
| 6 / scene-0225 | 09756a98db224673bfbdc95dc551915a | 3.438 | 1.879 | 0.002 | 3.436 | 仅规划改善 |
| 7 / scene-0066 | 7efe61368c96401e9cba997bddcdc71a | 3.416 | 0.024 | 0.025 | 3.392 | 仅规划改善 |
| 8 / scene-0161 | dee909131941447b98da1f253c64c698 | 3.159 | 2.565 | 0.047 | 3.112 | 仅规划改善 |

### 案例 1：scene-0100

- Scene token：`afd73f70ff7d46d6b772d341c08e31a5`；Sample token：`028a3f3a237e469cb099f6d9c8e7f2f4`；timestamp：`1533151471547121`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Wait at red light, oncoming cyclist, peds, parked bicycle, parked construction car。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0009 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.201 / 4.904 / 0.051**；1秒平均 1.179 / 1.347 / 0.048；2秒平均 2.129 / 2.929 / 0.049；3秒末端 5.955 / 10.086 / 0.056。
- 绝对改善 3.150 m，相对改善 98.40%。GT中心关联：19 / 6 / 2（GT=38）；三模型共同有效Agent轨迹数 2。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [0.00039999998989515007, -0.0003000000142492354]；Zero-shot [-0.008, 5.955]；第三组 [0.363, 10.079]；OEL [-0.002, 0.055]。
- 关键前方 car：GT instance index=6149，当前距离 9.729 m，未来GT静止；top1 ADE=4.368 / 5.252 / 1.519 m，FDE=7.858 / 9.005 / 2.368 m；aligned_ADE=3.952 / 4.942 / 1.868 m。检测中心误差=0.417 / 0.348 / 0.431 m，OEL对这个目标检测定位并未改善。
- 同帧反例：另一共同GT car #6157 的 ADE=0.101 / 5.187 / 7.157 m。两个共同Agent平均ADE=2.234 / 5.219 / 4.338 m，OEL整体比Zero-shot更差。不能把挑选出的关键目标改善写成全场Agent预测改善。控制目标单独图见 comparison_control_agent_6157.png/pdf。
- 失败现象：Zero-shot把静止前车预测为持续前行，自车规划也继续前行。OEL降低该前车的错误运动预测并更接近停车GT。相机可见前车与右侧重型施工车辆；这里只按图像确认存在，不推断遮挡导致错误。
- 论文适用性：**最值得优先采用，但必须附带上述反例与召回限制。**可说明特定停等情形下局部预测与规划共同改善；不支持检测提升、全场预测提升或直接因果结论。
- 对比图：[PNG](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/comparison.png)、[PDF](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/comparison.pdf)、[全景BEV](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/comparison_full.png)、[六相机](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/camera_mosaic.jpg)、[原始前相机](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/front_camera_original.jpg)、[连续帧GIF](visualizations/028a3f3a237e469cb099f6d9c8e7f2f4/sequence.gif)。

### 案例 2：scene-0226

- Scene token：`7ad327c8827849ed91136bb2d04acec9`；Sample token：`06b8c39139b44645974c4441eb10cbbf`；timestamp：`1532708001048648`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Heavy veh, turning heavy veh。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0529 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **5.201 / 2.181 / 0.025**；1秒平均 2.069 / 0.329 / 0.019；2秒平均 3.599 / 1.050 / 0.022；3秒末端 9.241 / 5.249 / 0.033。
- 绝对改善 5.176 m，相对改善 99.52%。GT中心关联：5 / 1 / 0（GT=17）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [0.029999999329447746, 0.004600000102072954]；Zero-shot [0.143, 9.245]；第三组 [0.043, 5.254]；OEL [-0.003, 0.004]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/06b8c39139b44645974c4441eb10cbbf/comparison.png)、[PDF](visualizations/06b8c39139b44645974c4441eb10cbbf/comparison.pdf)、[全景BEV](visualizations/06b8c39139b44645974c4441eb10cbbf/comparison_full.png)、[六相机](visualizations/06b8c39139b44645974c4441eb10cbbf/camera_mosaic.jpg)、[原始前相机](visualizations/06b8c39139b44645974c4441eb10cbbf/front_camera_original.jpg)、[连续帧GIF](visualizations/06b8c39139b44645974c4441eb10cbbf/sequence.gif)。

### 案例 3：scene-0233

- Scene token：`9e7d5adad1514dd79292e9318b7a443c`；Sample token：`0cd2d88a6ca34d5bbde873505e9043f4`；timestamp：`1532708379548207`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：A number of pedestrians crossing, pedestrian with suitcase。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0016 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.786 / 1.532 / 0.002**；1秒平均 0.816 / 0.121 / 0.002；2秒平均 2.065 / 0.614 / 0.002；3秒末端 8.334 / 4.080 / 0.003。
- 绝对改善 3.783 m，相对改善 99.94%。GT中心关联：15 / 11 / 0（GT=47）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [0.0012000000569969416, -0.00019999999494757503]；Zero-shot [-0.149, 8.332]；第三组 [0.038, 4.079]；OEL [0.004, 0.001]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/comparison.png)、[PDF](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/comparison.pdf)、[全景BEV](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/comparison_full.png)、[六相机](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/camera_mosaic.jpg)、[原始前相机](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/front_camera_original.jpg)、[连续帧GIF](visualizations/0cd2d88a6ca34d5bbde873505e9043f4/sequence.gif)。

### 案例 4：scene-0234

- Scene token：`0053e9c440a94c1b84bd9c4223efc4b0`；Sample token：`3481dbfd65864925b4a4b2d6b7256d44`；timestamp：`1532708429048702`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Truck, light turns green, peds, parked cars, right turn。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0011 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.719 / 3.864 / 0.005**；1秒平均 1.284 / 0.910 / 0.002；2秒平均 2.405 / 2.197 / 0.003；3秒末端 7.114 / 8.231 / 0.008。
- 绝对改善 3.714 m，相对改善 99.88%。GT中心关联：15 / 8 / 0（GT=34）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [-0.0006000000284984708, 0.0005000000237487257]；Zero-shot [-0.022, 7.115]；第三组 [0.25, 8.227]；OEL [0.007, -0.002]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/3481dbfd65864925b4a4b2d6b7256d44/comparison.png)、[PDF](visualizations/3481dbfd65864925b4a4b2d6b7256d44/comparison.pdf)、[全景BEV](visualizations/3481dbfd65864925b4a4b2d6b7256d44/comparison_full.png)、[六相机](visualizations/3481dbfd65864925b4a4b2d6b7256d44/camera_mosaic.jpg)、[原始前相机](visualizations/3481dbfd65864925b4a4b2d6b7256d44/front_camera_original.jpg)、[连续帧GIF](visualizations/3481dbfd65864925b4a4b2d6b7256d44/sequence.gif)。

### 案例 5：scene-0219

- Scene token：`bc8f2774ff4946d3965a807a6aa1b64f`；Sample token：`d71fcb840b2e4dfea958cc4a7eb69a6e`；timestamp：`1532707765149613`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Stopped at t junction, parked cars, cars。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.5607 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.566 / 2.354 / 0.112**；1秒平均 1.601 / 1.123 / 0.037；2秒平均 2.652 / 1.840 / 0.065；3秒末端 5.770 / 3.543 / 0.318。
- 绝对改善 3.453 m，相对改善 96.85%。GT中心关联：11 / 2 / 0（GT=43）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [-0.049800001084804535, 0.5372999906539917]；Zero-shot [0.376, 6.292]；第三组 [-0.964, 3.961]；OEL [-0.115, 0.226]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/comparison.png)、[PDF](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/comparison.pdf)、[全景BEV](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/comparison_full.png)、[六相机](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/camera_mosaic.jpg)、[原始前相机](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/front_camera_original.jpg)、[连续帧GIF](visualizations/d71fcb840b2e4dfea958cc4a7eb69a6e/sequence.gif)。

### 案例 6：scene-0225

- Scene token：`eae0cfe3be5f44a5be4f3e2c961397ed`；Sample token：`09756a98db224673bfbdc95dc551915a`；timestamp：`1532707960048142`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Wait at intersection, construction, peds crossing crosswalk, turn right, parking lot。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0008 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.438 / 1.879 / 0.002**；1秒平均 1.204 / 0.275 / 0.001；2秒平均 2.239 / 0.887 / 0.001；3秒末端 6.532 / 4.571 / 0.004。
- 绝对改善 3.436 m，相对改善 99.94%。GT中心关联：12 / 2 / 0（GT=23）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [0.0, -0.0]；Zero-shot [-0.198, 6.529]；第三组 [0.08, 4.57]；OEL [0.004, 0.001]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/09756a98db224673bfbdc95dc551915a/comparison.png)、[PDF](visualizations/09756a98db224673bfbdc95dc551915a/comparison.pdf)、[全景BEV](visualizations/09756a98db224673bfbdc95dc551915a/comparison_full.png)、[六相机](visualizations/09756a98db224673bfbdc95dc551915a/camera_mosaic.jpg)、[原始前相机](visualizations/09756a98db224673bfbdc95dc551915a/front_camera_original.jpg)、[连续帧GIF](visualizations/09756a98db224673bfbdc95dc551915a/sequence.gif)。

### 案例 7：scene-0066

- Scene token：`30e77a3561ce4f1bb4fd90e322ea29d7`；Sample token：`7efe61368c96401e9cba997bddcdc71a`；timestamp：`1533153418047006`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Parking lots, parked truck, construction, congestion, worker directing traffic, passing cars。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.1103 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.416 / 0.024 / 0.025**；1秒平均 0.858 / 0.007 / 0.003；2秒平均 1.953 / 0.006 / 0.005；3秒末端 7.278 / 0.091 / 0.095。
- 绝对改善 3.392 m，相对改善 99.28%。GT中心关联：15 / 4 / 0（GT=36）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [-0.010900000110268593, 0.10329999774694443]；Zero-shot [-0.056, 7.381]；第三组 [-0.009, 0.012]；OEL [0.001, 0.009]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：**反例/对照优先**。第三组 L2 比 OEL 略低，说明该帧的停车改善并非OEL独有，不宜作为OEL优于Planning-only的正例。
- 对比图：[PNG](visualizations/7efe61368c96401e9cba997bddcdc71a/comparison.png)、[PDF](visualizations/7efe61368c96401e9cba997bddcdc71a/comparison.pdf)、[全景BEV](visualizations/7efe61368c96401e9cba997bddcdc71a/comparison_full.png)、[六相机](visualizations/7efe61368c96401e9cba997bddcdc71a/camera_mosaic.jpg)、[原始前相机](visualizations/7efe61368c96401e9cba997bddcdc71a/front_camera_original.jpg)、[连续帧GIF](visualizations/7efe61368c96401e9cba997bddcdc71a/sequence.gif)。

### 案例 8：scene-0161

- Scene token：`0d2cc345342a460e94ff54748338ac22`；Sample token：`dee909131941447b98da1f253c64c698`；timestamp：`1526915243547836`。
- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：Car overtaking, parking lot, peds, ped exiting car, objects on the ground。
- 本帧可验证行为：command=straight，GT自车3秒轨迹总长 0.0088 m；这是停车/近停车案例。
- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **3.159 / 2.565 / 0.047**；1秒平均 1.149 / 0.554 / 0.044；2秒平均 2.078 / 1.355 / 0.046；3秒末端 5.967 / 5.833 / 0.047。
- 绝对改善 3.112 m，相对改善 98.52%。GT中心关联：20 / 7 / 0（GT=41）；三模型共同有效Agent轨迹数 0。
- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT [-0.0015999999595806003, 0.0]；Zero-shot [-0.094, 5.966]；第三组 [0.065, 5.832]；OEL [0.014, 0.045]。
- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。
- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。
- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。
- 对比图：[PNG](visualizations/dee909131941447b98da1f253c64c698/comparison.png)、[PDF](visualizations/dee909131941447b98da1f253c64c698/comparison.pdf)、[全景BEV](visualizations/dee909131941447b98da1f253c64c698/comparison_full.png)、[六相机](visualizations/dee909131941447b98da1f253c64c698/camera_mosaic.jpg)、[原始前相机](visualizations/dee909131941447b98da1f253c64c698/front_camera_original.jpg)、[连续帧GIF](visualizations/dee909131941447b98da1f253c64c698/sequence.gif)。

## 6. 对 Reviewer 1 的可支持表述

最有针对性的是 scene-0100：可以回答 source model 在“前车与自车停等、却预测继续前行”的具体条件下发生了什么，并给出两种适应方式的真实量化比较。scene-0226 展示最大的规划改善，scene-0233/scene-0234 可作不同场景的规划备选；scene-0066 是第三组已能改善的对照。上述场景不能证明跨城分布变化就是个例错误的因果来源；本次没有同道路跨域配对、干预实验或attention归因。

可供 Section VI-D 使用的保守英文段落（应结合原论文命名与图号调整）：

> In a Boston stop-and-wait scene, the Singapore-trained source model predicts forward motion for a stationary lead vehicle and also produces an advancing ego trajectory. OEL-AD reduces the ego 3-s mean L2 error from 3.201 m to 0.051 m, compared with 4.904 m for adaptation using planning and map supervision without the Evo loss. For the same matched lead vehicle, top-1 ADE/FDE decreases from 4.368/7.858 m to 1.519/2.368 m. This illustrates a localized association between improved motion prediction and planning. It does not establish a causal mechanism or scene-wide perception improvement: detection matches decrease from 19/38 to 2/38, and the mean ADE over the two agents matched by all methods increases from 2.234 m to 4.338 m.

不应写成“跨区域shift导致perception/prediction错误，OEL修复所有模块并因此恢复规划”。本批实验只能给出局部预测与规划改善的例证，检测诊断反而提示退化；还存在规划重评分不一致。若修改稿的核心主张必须依赖完整链条，需要在统一解码设置下重新推理或使用另外确实改善感知的实验，不能通过本次可视化筛选制造该结论。

## 7. 可复现运行与文件

所有新文件仅位于 reviewer_case_study；没有修改原始代码、配置、权重、pkl，也没有将本工作接入训练/推理入口。原项目原本存在的未提交改动记录于 git_status_at_audit.txt。复用原有代码是只读 AST 提取 PlanningMetric.compute_L2、BEVRender.draw_map_gt 与 box3d_to_corners；上述独立分析图不导入/注册项目训练插件；新增原生流程则直接导入并执行原始Visualizer及其BEV/Cam渲染器，源码保持不变。轨迹直接来自给定输出，无平滑、人工校正或二次积分。GT、预测、坐标窗[-18,18]×[-18,25]m及3秒时域在三模型间一致；另附±45m全景。绿色自车GT、橙色自车预测、灰虚线GT框、蓝色预测框、青色Agent GT、洋红关键Agent top1。

从项目根目录运行：

```bash
bash reviewer_case_study/run_analysis.sh
```

Python环境：../Anaconda/envs/sparsedrive/bin/python（torch1.13.0+cu116 / numpy / scipy / pyquaternion / matplotlib / Pillow）。不需要CUDA推理；CPUUnpickler对原保存CUDA:2/3张量显式map_location=cpu。缓存记录原结果/GT大小与mtime，审计清单额外保存SHA256；若要完整重建独立缓存，可手动移走 reviewer_case_study/*_compact_v3.pkl 后重跑。

主要输出：planning_candidates.csv（严格31帧）、planning_broad_screen.csv（宽筛144帧）、case_study_ranking.csv、agent_metrics.csv、recommended_cases.csv（8个展示备选，含证据标签）、planning_all_matched.csv、behavior_stratification.csv、detection_whole_set.csv、identity_audit.csv、input_manifest.json、visualizations/。每个案例有独立camera来源与连续帧token清单。阈值敏感性、反例和无法匹配数量均保留，未为凑5–10个成功案例而隐藏负结果。
