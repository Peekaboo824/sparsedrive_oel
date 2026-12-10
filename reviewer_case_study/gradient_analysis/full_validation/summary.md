# 全验证集 Evo 单步更新：原始 Planning Scores 诊断

**本次已实际完成全量模型前向，并非把原9帧结果扩充或复制。**

- 原验证集全部3,727帧均保存六条候选、原始logits和碰撞重评分后的logits；其中实际有3,163帧具有完整3秒Planning GT。其余564帧不补造GT，也不计入这些统计。
- 原(a)—(c)表基于三个旧输出的可靠共同匹配，含3,159个完整GT帧；另有4个GT完整帧未进入原共同匹配表。新推理直接记录sample token，四帧均纳入全量主统计，并使用原road_geometry.py同一地图规则补齐分类。原3,159帧的结果也独立保存，以便组合图各面板使用相同队列。
- Evo-off使用共同源域初始化；Evo-on是原3个有效训练对各自从同一初始化独立执行一次Evo-only SGD更新。训练匹配数1/2/5。不是最终OEL-AD模型和Planning-only模型的比较，也不是完整适应训练。
- 全验证集共9,489个更新前后配对，但只有3,163个不同验证帧。主表先平均每帧3个训练方向，再计算帧加权均值及95% scene-cluster bootstrap CI（10,000次，seed=0）；各方向单独统计也已保存。
- 每帧重置原生时序状态，重放同scene前最多2帧预热；开头不足2帧时使用实际可用帧。Batch=1、FP32、TF32关闭。原生collision rescore启用，旧correct_ego_box_offset=False在所有条件保持一致。
- 本次沿用原9帧机制诊断的时序重置协议；原(a)—(c)推理输出使用的长期时序历史可能不同，因此本次源模型L2/Regret用于单步配对诊断，不直接替换原论文主表。
- Margin固定为未更新候选中GT Avg L2最小模式的raw logit减其余模式最大raw logit；该模式编号在更新后保持固定。正ΔMargin较好。Regret=所选候选Avg L2−该条件候选最小Avg L2；负ΔRegret较好。

|道路|有效帧/scene|Evo-off Margin|Evo-on Margin|配对ΔMargin [95% CI]|ΔRaw Regret (m)|Raw/Post模式切换数（分母=3×帧数）|
|---|---|---|---|---|---|---|
|All|3163/94|-0.14607434|-0.14609980|-2.5462069e-05 [-0.0001343557, +8.1822516e-05]|+0.00030674287|36/75（9489）|
|Straight|1412/85|-0.15455166|-0.15459683|-4.5166306e-05 [-0.00026253424, +0.00018000258]|+0.00014781016|20/46（4236）|
|Curved|234/18|-0.03132556|-0.03164402|-0.00031845862 [-0.00076447705, +0.00019716027]|+0.0004892627|3/7（702）|
|Intersection|1517/78|-0.15588399|-0.15584592|+3.8073577e-05 [-5.0102725e-06, +8.3451906e-05]|+0.00042652094|13/22（4551）|

全量配对ΔMargin的scene-bootstrap区间包含0，当前结果未显示稳健的平均raw Margin改善。

## 数值重放及解释范围

在94个scene中各用由scene token和固定seed确定的RNG抽取1个具有两帧预热的有效帧，额外做两次无更新完整前向。观测最大raw-logit差为0.00578022，固定Margin最大绝对差为0.0058119297；raw/post模式切换分别0/0次。这些是有限重复的观测差异，不是严格误差界或显著性阈值。原生CUDA算子仍可能存在微小数值差异。另保留每scene首个有效帧（通常无预热）的缓存/完整前向检查，避免将其误当主要两帧预热的数值波动参考。

全量Evo更新观察中，Margin提高4780次、降低4698次。判断整体改善应查看配对ΔMargin及其scene CI，同时结合重放波动、各训练方向差异和选模是否改变，不能仅依据Evo-on/off两个绝对均值的大小。

全量验证覆盖只扩大了评估范围，训练干预仍只有3个单步方向；不能据此将最终OEL-AD的长期规划收益全部归因于原始评分头改善。

## 文件

- `score_margin_by_scenario.csv`：全量四类主统计及配对CI。
- `matched_score_margin_by_scenario.csv`：原3,159帧共同匹配队列的同口径统计，对应组合图(d)。
- `per_training_direction_summary.csv`：三个更新方向分别统计。
- `per_frame_metrics.csv`、`paired_changes.csv`：逐sample token指标及配对变化。
- `six_mode_scores.csv`：每个有效帧四条件的六模式原始/重评分logits及候选误差。
- `results/scene_outputs/*.npz`：全部3,727帧四条件的真实轨迹和评分。
- `no_update_replay.csv`：94个scene各一个固定随机两帧预热样本的188次无更新重复及数值波动；`cached_first_frame_replay.csv`为补充首帧缓存检查。
- `training_replay.json`、`training_gradients/*.pt`：真实训练匹配检查和共享给两个worker的相同梯度（未保存新模型权重）。
- `protocol.json`、`validation_manifest.csv`、`input_manifest.json`、`validation_results.json`：协议、样本覆盖、输入SHA和核验。
- `legacy_nine_frame_crosscheck.csv`：原9帧均被新全量覆盖，GT完全一致；记录源模型重放的数值差异。
- `figures/full_validation_score_margin.*`、`full_validation_paired_changes.*`、`full_validation_mode_changes.*`：全量图。
- 原`mode_selection/draw_fig.py`仅更新(d)对应16个数值，其他代码保持完全一致；为兼容原对称yerr结构，以真实95%区间两侧较大距离作为半宽。该图的源码注释按原要求未改。

复现：`bash reviewer_case_study/gradient_analysis/full_validation/run.sh`。两个推理worker按完整scene分片；同一初始checkpoint、同一保存梯度和参数更新用于所有scene。
