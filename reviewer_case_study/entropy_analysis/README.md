# Planning Uncertainty Analysis — 实际 Zero-shot Boston 验证实验

所有图表来自实际模型前向与原生评估。已有源代码、权重、原始 results.pkl 和已有实验产物保持只读；本次文件均新增于本目录。完整输入指纹见 `input_manifest.json`，结束时核验见 `validation_results.json`。

## 主要结果

- 输入 **3727** 帧；完整 3 秒 GT 的有效样本 **3163** 帧，来自 **94** 个 scene；排除 **564** 帧不完整 GT。保留全部可评估帧，不沿用多模型交集筛选。
- 有效样本总体 Avg. L2 = **0.857535 m**；Avg. collision = **0.402220%**。
- Spearman **ρₛ = 0.074635**；名义双侧 **p = 2.6488345e-05**；95% scene-cluster bootstrap CI **[0.011260, 0.139313]**。
- 原始阈值 **H > 0.2 nats** 的有效样本触发比例 **100.000000%**。

| 分组 | N | 平均熵 (nat) | Avg. L2 (m) [95% CI] | Avg. collision (%) [95% CI] |
| --- | --- | --- | --- | --- |
| Q1 | 633 | 1.773837 | 0.7447 [0.6698, 0.8162] | 0.0570 [0.0083, 0.1339] |
| Q2 | 633 | 1.778376 | 0.8227 [0.7560, 0.8860] | 0.0790 [0.0000, 0.2444] |
| Q3 | 633 | 1.780003 | 0.9210 [0.8244, 1.0243] | 0.3555 [0.0264, 0.7535] |
| Q4 | 632 | 1.782379 | 0.8935 [0.7779, 1.0137] | 0.7823 [0.1666, 1.7273] |
| Q5 | 632 | 1.787074 | 0.9059 [0.8248, 0.9928] | 0.7384 [0.2140, 1.4242] |

The scene-cluster interval excludes zero, supporting a positive association in this target-domain cohort. Higher entropy has a weak positive association with planning L2 in this cohort; the quintile means are not strictly monotonic.

| Q5 − Q1 | 差值 | scene bootstrap 95% CI |
| --- | --- | --- |
| avg_planning_l2 | 0.161244 | [0.063495, 0.265013] |
| avg_collision_pct | 0.681349 | [0.151996, 1.370338] |

该帧级相关系数较小，关联较弱；L2 与碰撞率的五分位数组均不是严格单调递增。结论只适用于这一目标域样本集中的不确定性与绝对误差关联。没有源域对照，不能将绝对 L2 直接称为逐帧 domain-shift degradation；不能把相关性解释为熵导致误差，也不能区分 domain shift 与多个合理规划选项。分位数组的碰撞趋势属于描述性结果，特别留意稀疏碰撞事件和置信区间。

## 原始结果结构与真实 Trigger

指定原结果：`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/zeroshot_singapore_stage2/eval_boston_20261031_102036_899202993/results.pkl`。

实际检查全部 3727 条结果，未保存原始 planning logits。`planning_score` 为 `HierarchicalPlanningDecoder.decode()` 在 `select()` 与 collision-aware `rescore()` 之后保存的 sigmoid 分数。**不从这些分数反推 Trigger 熵**。详细形状见 `saved_result_structure.json`。

原始 Trigger 位于 `projects/mmdet3d_plugin/models/sparsedrive.py::SparseDrive.get_evo_loss`：最后一层 `model_outs_t[3]['classification'][-1][b]` reshape 为 `(3,6)`，按 `gt_ego_fut_cmd.argmax()` 选导航分支，保留该分支全部 **6** 个候选。在 collision-aware re-scoring 前执行：

```python
plan_probs = torch.softmax(scores_for_entropy, dim=-1)
entropy = -(plan_probs * torch.log(plan_probs + 1e-9)).sum()
# Trigger iff entropy > 0.2
```

使用自然对数、不归一化、不使用 sigmoid focal probabilities、不根据最终单条轨迹反推。保留原始 epsilon `1e-9` 和 logits 的实际 FP32 精度。全部帧的导出熵又通过原文件中这段代码的 AST 原样执行核验；最大绝对误差 **3.57627869e-07** nat；float64 独立计算最大差异 **2.7345583e-07** nat，阈值判断逐帧一致。

## 新推理与样本对齐

- Checkpoint：`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth`（严格加载，不更新参数、不写权重）。
- 配置：`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/projects/configs/sparsedrive_small_stage2_zeroshot_rescore_fixed.py`；其 `_base_` 同时保存 SHA256；本次有效配置为 `export_effective_config_rank0.py` / `export_effective_config_rank1.py`。
- 使用原 `wrap_fp16_model`、seed=0、deterministic=True、batch size=1、原测试 pipeline，以及原 `DistributedSampler` 的两份完整时序分片。顺序处理每份数据，让原模型自己维护时序缓存；没有改成逐帧短 warmup。
- 原 decoder 的 `use_rescore=True`、`correct_ego_box_offset=True` 保留。`export_logits.py` 只注册 head forward hook，clone 原始 logits，再让原 forward 继续生成实际最终轨迹。没有修改 decoder、planning head、trigger 或模型源文件。
- 仅在运行时 Collect metadata 中增加 `token`，不改 tensor 输入、数据增强或导航命令。记录 pipeline 真实 token、scene、timestamp；assert 与 annotation 相符。熵和轨迹来自 **同一 forward**，再按 sample_token 与 GT join；不假设两个文件的索引对应。
- `export_rank*.npz` 保存所有 3727 帧的原始 `(3,6)` logits、导航分支、实际导出熵、最终轨迹、候选、重评分后分数以及历史 ego anchors。`aligned_native_metrics.npz` 保存所有有效帧及逐步原生指标。`ego_anchor_tail` 的初始缺失历史用 NaN 填充，仅作为对齐证据保存，不参与熵、GT 或性能计算。
- 历史 `results.pkl` 没有 token。复用已经过 pose fingerprint 唯一匹配的 `zeroshot_compact_v3.pkl` 仅作历史结果交叉检查；核验其结果文件 bytes/mtime 与本次 SHA256 基线。可核验 **3726** 个历史 token；最终轨迹逐元素相等 **0** 帧，≤1 mm **92** 帧，最大差异 **7.81458044 m**，中位差异 **0.0344079733 m**。逐 token 差异保存在 `original_result_replay_crosscheck.csv`。
- **本分析的主表使用新导出的同次前向 logits 与轨迹，不把新 logits 配到旧轨迹上。** 重跑与历史输出的浮点/轨迹差异如上透明保留，不能声称恢复了历史原始 logits。另对相同的前 4 个 token 独立重复推理，logits 最大差异 9.29832458e-05、熵最大差异 1.07288361e-06 nat、轨迹坐标最大差异 0.000733375549 m，详见 `smoke_replay_validation.json`。虽然开启 deterministic 标志，原生 GPU 路径仍未达到逐位一致；保存的真实 logits 和 bootstrap 抽样可精确复现本次下游统计。已有 `gradient_analysis/full_validation` 使用 FP32、短 warmup、不同 offset 设置，故未混入本实验。

## PlanningMetric 协议

直接 import 并逐帧调用未修改的 `PlanningMetric.update()` / `.compute()`；GT 来自原配置 `eval_config` 构建的 dataset，`gt_ego_fut_trajs.cumsum(0)` 仅做一次。

- `L2@1s/2s/3s` 是前 2/4/6 个 0.5 秒点的累计平均距离，**不是** 1/2/3 秒终点距离。
- `Collision@1s/2s/3s` 是原生 **obj_box_col** 在前 2/4/6 步的累计平均；保留 GT 碰撞屏蔽、原始车框尺寸、航向与 0.5 m offset。
- Avg. L2 = 三个累计均值再平均；Avg. Collision 同理。CSV `avg_collision` 为 **[0,1] 比例**；`avg_collision_pct`、统计表与图为 **百分数**。
- 未修改坐标变换或碰撞检测；调用 native `.update()` 时 clone 轨迹，避免其原地 x-flip 污染导出数据。
- 完整性检查：重复 token、缺失 logits、NaN/Inf logits、NaN/Inf 有效 GT 和指标均为 0；不完整 GT 单独写入 `excluded_samples.csv`。与历史逐帧指标独立一致性核验帧数：0（仅使用轨迹逐元素相同的帧）。

## 分位数组与统计方法

按 `(planning_entropy, sample_token)` 升序确定完整顺序，用 `numpy.array_split` 切成五个连续等频组；前 `N % 5` 组各多 1 帧。相同熵按 token 确定稳定次序，允许跨组、明确记录，不丢弃任何样本。共有 **3111** 个不同熵值，重复值额外帧数 **52**。实际成员、排名边界与 token 边界分别保存在样本表和 `entropy_quantile_boundaries.csv`。插值分位点保存在 `protocol.json`，不代替实际 rank 分组规则。

| 分组 | 排序名次 (1-based) | 实际 H 最小值 | 实际 H 最大值 | 跨界重复熵 |
| --- | --- | --- | --- | --- |
| Q1 | 1–633 | 1.595009089 | 1.777501583 | False |
| Q2 | 634–1266 | 1.777504802 | 1.779228210 | False |
| Q3 | 1267–1899 | 1.779229879 | 1.780867815 | False |
| Q4 | 1900–2531 | 1.780869961 | 1.784721017 | False |
| Q5 | 2532–3163 | 1.784723759 | 1.790811062 | False |

Spearman 使用 `scipy.stats.spearmanr`（重复值使用平均秩）输出双侧渐近 p-value。**同一 scene 相邻帧相关，所以名义样本级 p-value 不能当作独立帧严格证据**。

95% CI：对全部 **94** 个 scene 有放回抽样，每次保留入选 scene 的全部帧，按帧加权计算均值；**10,000** 次，seed=`20261105`。各分组使用原始数据确定的固定成员，同一组 scene 抽样同时用于所有分组、两种指标和 Q5−Q1 差值。分组 CI 条件于观测到的分组边界，不包括重新估计分位点的误差。Spearman 每次重新计算平均秩。保留 `bootstrap_replicates.npz` 全部抽样索引和估计量；不存在空组 draw 或未定义的相关 draw。Scene bootstrap 假设不同 scene 可作为独立采样单位，仍不能消除相同日志/路线之间的相关性。

## 原始阈值补充

| 触发组 | N | 占比 (%) | Avg. L2 (m) | Avg. collision (%) |
| --- | --- | --- | --- | --- |
| not_triggered_H_le_0.2 | 0 | 0.0000 | N/A (empty) | N/A (empty) |
| triggered_H_gt_0.2 | 3163 | 100.0000 | 0.8575 | 0.4022 |

所有输入帧（包含不完整 GT）的触发比例另记录为 100.000000%。如果未触发组为空，则没有可估计的未触发组性能，不能捏造比较。阈值比例属于本 Boston zero-shot eval cohort，不代表训练时或其他模型中的触发比例。

## 科研图与论文材料

- `figures/entropy_vs_performance.pdf`：矢量 PDF、7.16 × 2.75 inch 跨栏布局、嵌入真实 Times New Roman。
- `figures/entropy_vs_performance.png`：400 DPI、2864 × 1100 px。
- 图中点估计与 CI 只来自实际 CSV；所有文字/坐标轴/图框/柱边框/误差棒为黑色，低饱和青灰填充、浅灰虚线网格、白色背景。
- `figure_caption.txt`：英文图注；`manuscript_paragraph.txt`：英文论文段落；`manuscript_table.tex`：LaTeX 数值表。
- 字体从原始 corefonts Times 安装包解压到本目录 `fonts/`，没有安装到系统；来源和 SHA256 见 `fonts/provenance.json`。绘图只向当前进程的 Matplotlib 注册本地字体。

### Manuscript paragraph

We examine planning uncertainty on 3,163 Boston validation frames from 94 scenes using the Singapore-pretrained zero-shot model. Entropy is computed from the six raw planning logits in the navigation-command branch, before collision-aware rescoring, using exactly the OEL-AD trigger. Performance is evaluated on the actual final, rescored trajectory with the original PlanningMetric. The Spearman correlation between entropy and average planning L2 is 0.075 (95% scene-cluster bootstrap CI [0.011, 0.139]; nominal two-sided frame-level p=2.65e-05). From the lowest to highest entropy quintile, average L2 changes from 0.745 to 0.906 m, and average collision rate changes from 0.057% to 0.738%. The scene-cluster interval excludes zero, supporting a positive association in this target-domain cohort. Higher entropy has a weak positive association with planning L2 in this cohort; the quintile means are not strictly monotonic. Entropy measures decision uncertainty and can also reflect multiple plausible choices; this single-target-domain analysis does not identify its cause or validate entropy as a distribution-shift detector. The original threshold of 0.2 nats triggers on 100.00% of valid frames in this cohort. The frame-level p-value is descriptive because adjacent frames are dependent; interpretation relies on the scene-cluster interval.

## 复现

从项目根目录运行，使用已有 `../Anaconda/envs/sparsedrive/bin/python`。所有新增 Python 以 `PYTHONDONTWRITEBYTECODE=1` 运行，避免生成原目录的 pycache。已导出的文件有防覆盖检查；如需全新推理，先另行保存本次新增目录再在空目录运行同一套新增脚本，或仅重做下游统计。

```bash
# 新实验空目录：先记录原文件指纹和实际结果结构
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/audit_inputs.py
# 两个原 sampler 分片；可同时运行，CUDA_VISIBLE_DEVICES 选择实际 GPU
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/export_logits.py --rank 0
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/export_logits.py --rank 1
# 已有导出可从此重跑；不会更改任何旧项目文件
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/evaluate_per_sample.py
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/analyze_statistics.py --bootstrap 10000 --seed 20261105
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/plot_results.py
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/write_report.py
PYTHONDONTWRITEBYTECODE=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/entropy_analysis/validate_results.py
```

输入代码、checkpoint、原始结果与注释均有 SHA256 指纹；验证脚本检查本次实验前后原文件未改变。环境版本见 `export_rank0.json`，样本协议见 `protocol.json`。
