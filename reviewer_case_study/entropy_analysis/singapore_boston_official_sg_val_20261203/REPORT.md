# Singapore 与 Boston 的熵—规划性能分析

**Singapore 的 2929 个输入帧均与该 checkpoint 的训练集重叠。这里的官方 val 名称不代表对该 checkpoint 的独立测试。**

沿用同一个 Singapore 预训练 checkpoint，以及原 Boston 实验保存的完整有效配置。Singapore 重新顺序推理；Boston 复用已有同次前向的真实原始 logits 和最终轨迹评估结果。所有统计只保留完整 3 秒 GT，不按熵、误差或碰撞结果筛选。

| 区域 | 有效帧 | 场景 | 平均熵 (nat) | Avg. L2 (m) | Avg. collision (%) |
|---|---:|---:|---:|---:|---:|
| Singapore | 2491 | 73 | 1.748143 | 0.661712 | 0.062447 |
| Boston | 3163 | 94 | 1.780331 | 0.857535 | 0.402220 |
| Combined | 5654 | 167 | 1.766150 | 0.771260 | 0.252525 |

| 区域 | 指标 | Spearman ρ | 95% scene bootstrap CI |
|---|---|---:|---|
| Singapore | avg_planning_l2 | 0.263746 | [0.163597, 0.369825] |
| Singapore | avg_collision_pct | 0.043431 | [-0.000478, 0.083280] |
| Boston | avg_planning_l2 | 0.074635 | [0.014063, 0.138203] |
| Boston | avg_collision_pct | 0.078777 | [0.034959, 0.124313] |
| Combined | avg_planning_l2 | 0.190172 | [0.132138, 0.251367] |
| Combined | avg_collision_pct | 0.077247 | [0.042837, 0.111700] |

ρ>0 表示熵越高指标倾向越大；ρ<0 表示倾向越小。绝对值越接近 0，单调关联越弱。区间跨 0 时不能据此断言存在稳定的正/负关联。

L2 是距离误差指标，并不是训练时 loss。Avg. L2 为前 2/4/6 个时间点累计均值再平均；碰撞率同样对原生 obj_box_col 累计均值取平均，保留 GT 碰撞屏蔽和原车框几何。

每个区域各自按熵排序分五等份；Combined 将两地全部有效帧合并后重新分五等份。各图的 Q1/Q5 不对应相同熵边界。`entropy_quintiles_by_region.csv` 记录真实熵范围以及每组 Singapore/Boston 帧数，便于检查合并趋势是否伴随区域构成变化。

95% CI 使用 10,000 次整场景 bootstrap；Combined 在区域内分别抽样场景，固定观测区域场景数量。相关系数每次重新计算包含重复样本的秩；分位组成员固定。所有抽样和估计量保存在 `*_bootstrap.npz`。

## 图表

- `entropy_vs_performance_by_region.png/pdf`：Singapore、Boston、合并后三行；左列 L2、右列 collision。
- `entropy_vs_performance_combined.png/pdf`：合并后两幅柱状图。
- `entropy_scatter_and_distribution.png/pdf`：全范围真实熵分布、全部逐帧散点，以及每区域 20 个等频分组的均值连线。

## 复现

从项目根目录使用 `../Anaconda/envs/sparsedrive/bin/python -B`。依次运行本目录的 `prepare.py`、两份 `export_singapore.py --rank 0/1`（分别设置 CUDA_VISIBLE_DEVICES=0/1）、`evaluate_singapore.py`、`analyze_regions.py --bootstrap 10000`。已有导出文件有防覆盖检查。原有 Boston 产物不覆盖。

实验选择、训练重叠审计见 `cohort_audit.json`；评估完整性见 `evaluation_audit.json`；输入 SHA256 见 `input_manifest.json`；统计约定见 `protocol.json`。

## 结果解读

- Singapore / avg_planning_l2：ρ=0.2637，95% CI [0.1636, 0.3698]；正相关。
- Singapore / avg_collision_pct：ρ=0.0434，95% CI [-0.0005, 0.0833]；置信区间跨 0，关联方向不确定。
  该相关系数的 3/10000 次 bootstrap 因指标无变化而未定义；CI 使用其余可定义重复样本。
- Boston / avg_planning_l2：ρ=0.0746，95% CI [0.0141, 0.1382]；正相关。
- Boston / avg_collision_pct：ρ=0.0788，95% CI [0.0350, 0.1243]；正相关。
- Combined / avg_planning_l2：ρ=0.1902，95% CI [0.1321, 0.2514]；正相关。
- Combined / avg_collision_pct：ρ=0.0772，95% CI [0.0428, 0.1117]；正相关。

合并后 Q1→Q5 的 L2 均值从 0.6011 增至 0.8850 m，碰撞率从 0.0147% 增至 0.6391%；五组均值均逐组上升。但逐帧相关系数仍较小，不能由分组趋势推断出强预测能力。

合并后 Q1 的 Boston 比例为 25.2%，Q5 为 69.4%。区域构成随熵分组变化，因此合并关联包含区域间差异，不能全部解释为同一区域内的熵—误差关系。

两个区域的全部有效帧都满足原始阈值 H>0.2 nat，该阈值在本队列不能形成触发/不触发性能对照。

输入核验通过：原始 checkpoint、标注、Boston 结果 CSV、原始导出配置和评估实现的 SHA256 均保持不变；Boston 的原始 L2 Spearman 点估计精确复现。
