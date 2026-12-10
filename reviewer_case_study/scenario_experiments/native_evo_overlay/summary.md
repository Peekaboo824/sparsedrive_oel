# Planning柱形图叠加分道路Native Evo返回值

**当前主图已合并为单一绘图区域：每方法按L2→Collision相邻排列，同色系深浅区分指标，并保留Evo点线。当前图片与复现脚本见[合并布局说明](combined_plot_summary.md)。下文的分组统计与归约定义保持适用，旧双子图另行保留。**

按用户指定保留原始All值0.286、0.638、0.071，并在All、Straight、Curved、Intersection的Boston三模型柱子横坐标上，叠加黑色圆点与虚线。左右轴分别为原Planning指标与Native Evo返回值；Singapore训练参考没有Evo结果，不补零或虚构点。

## 实际结果

| 道路形式 | Zero-shot | Planning-only | OEL-AD | 参与该组均值的batch数 |
| --- | --- | --- | --- | --- |
| All | 0.285896 | 0.638474 | 0.070863 | 480 |
| Straight | 0.267514 | 0.508270 | 0.045206 | 398 |
| Curved | 0.237226 | 0.442276 | 0.000000 | 201 |
| Intersection | 0.313384 | 0.553755 | 0.030532 | 403 |

## 分组与归约协议

- 使用scenario_experiments/scenario_labels.csv中原Planning图相同的3,159个sample token道路标签：Straight 1,410、Curved 234、Intersection 1,515。按sample token关联原生重放保存的逐帧输出，不使用数组位置匹配，也不使用Agent感知/预测GT重新计算残差。道路标签本身仍采用既有ego路径与地图定义。
- 原0.286/0.638/0.071是每模型480次get_evo_loss batch返回值的均值，包含空分支零返回以及scene末帧/padding槽位。All点直接使用保存的原生返回，未重新缩放。
- 原batch会混合多个scene和道路类别。对每个道路类别，在每个原batch中仅取该类实际、已有道路标签的帧；若有成功匹配帧，对这些帧原生mean-coordinate L1取均值；若该类帧存在但全无匹配，则按原生规则返回0；若该batch没有该类帧，则不进入该类的batch均值。随后对含该类的batch等权平均。
- 子组剔除非该组帧后重做原生归约，不把整个混合batch的loss贴到该类别，也不将原batch值重复分配给所有帧。场景末尾没有原Planning道路标签的帧和padding不纳入子组。
- 因此：**All保留历史原生audit范围，而道路子组使用原Planning道路标签范围，二者不是完全相同cohort；各道路组还可能共享原batch。** 所以不能将三类均值按帧数简单加权并要求等于历史All。这是对用户指定原始All值的保留，并非声称它们是一个可加的逐帧指标。图下注释和CSV均标明这一点。
- 另提供统一cohort图：All也限定原Planning的3,159帧，并采用同一“先batch内非空帧均值/全空零，再batch均值”的规则。其All值会变化，见下表；该版更适合要求All与子组样本范围一致的正文。batch归约仍非线性，子类均值也不要求按帧数加权回All。

| 方法 | 历史All（主图保留） | 统一道路cohort的All（补充图） | 统一cohort的batch数 |
| --- | --- | --- | --- |
| zeroshot | 0.285896455 | 0.287994871 | 408 |
| planning_only | 0.638473550 | 0.641180418 | 408 |
| oel | 0.070862984 | 0.068817827 | 408 |

## 零返回的解释

本图绘制的是用户指定的“包含空分支的原生返回均值”，不是仅成功匹配目标的几何残差。尤其Curved的OEL-AD返回0来自该组无有效匹配，不是物体位置预测完美一致。每组空batch比例、有效帧/Query数均保存于native_evo_by_road.csv。不要仅凭点线降低，推断内部协调改善或Planning收益的因果机制。

## 输出与复现

- [保留历史All的主图PDF](experiment1_planning_with_native_evo.pdf) / [PNG](experiment1_planning_with_native_evo.png) / [SVG](experiment1_planning_with_native_evo.svg)。此图已同步到../figures/experiment1_planning和experiment1_planning_annotated。
- [统一cohort对照图PDF](experiment1_planning_with_native_evo_consistent_cohort.pdf) / [PNG](experiment1_planning_with_native_evo_consistent_cohort.png)。
- [分组数值与样本数](native_evo_by_road.csv)、[逐batch子组归约](batch_road_reductions.csv)、[逐帧道路归属](frame_road_membership.csv)、[点柱横坐标核验](plot_points.csv)、[输入manifest](input_manifest.json)、[验证](validation_results.json)。
- 绘图前旧版本保存在previous_figures/，原始模型、原生代码、实验pkl、道路标签与Planning/Evo逐帧指标均未修改。
- 复现：在项目根目录运行`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/native_evo_overlay/build_overlay.py`。
