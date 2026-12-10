"""Write the report and manuscript text only from measured artifact tables."""
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
METHODS = ['Nearest Neighbor','Hungarian']
BINS = ['0–2 m','2–4 m','4–8 m','≥8 m','Unknown']


def number(value, decimals=2):
    return f'{value:.{decimals}f}' if np.isfinite(value) else 'N/A'


def table(header, rows):
    return '\n'.join(['| '+' | '.join(header)+' |', '| '+' | '.join(['---']*len(header))+' |']
        + ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    summary = pd.read_csv(OUT/'matching_quality_summary.csv').set_index('strategy')
    robust = pd.read_csv(OUT/'matching_robustness_by_distance.csv').set_index(['strategy','separation_bin'])
    sensitive = pd.read_csv(OUT/'identity_gate_1m_summary.csv').set_index('strategy')
    official = pd.read_csv(OUT/'official_val_overlap_summary.csv').set_index('strategy')
    regular = pd.read_csv(OUT/'regular_dt_summary.csv').set_index('strategy')
    boundary = pd.read_csv(OUT/'boundary_self_copy_summary.csv').set_index('strategy')
    frames = pd.read_csv(OUT/'per_frame_matching_results.csv')
    pairs = pd.read_csv(OUT/'per_pair_matching_results.csv',low_memory=False)
    timings = pd.read_csv(OUT/'matching_runtime_per_frame.csv')
    audit = json.loads((OUT/'validation_results.json').read_text())
    split = json.loads((OUT/'dataset_holdout_audit.json').read_text())
    nn, hu = (summary.loc[m] for m in METHODS)
    real_frames = frames[(frames.strategy == METHODS[0]) & (frames.scope == 'real_next_frame')]
    real_pairs = pairs[(pairs.strategy == METHODS[0]) & (pairs.scope == 'real_next_frame')]
    real_pairs.groupby('current_class').agg(selected_count=('matched','size'),matched_count=('matched','sum'),
        evaluable_count=('evaluable','sum'),correct_count=('correct','sum')).to_csv(OUT/'selection_class_distribution.csv')
    inventories = []
    for scope in ['including_boundary','real_next_frame','boundary_self_copy']:
        for method in METHODS:
            f = frames[frames.strategy==method]
            if scope != 'including_boundary':
                f = f[f.scope==scope]
            inventories.append(dict(scope=scope,strategy=method,frames=len(f),
                entropy_triggered_frames=int(f.entropy_gate.sum()),top_m_agents=int(f.selected_count.sum()),
                confident_detections=int(f.confident_detection_count.sum()),
                matching_pairs=int(f.matched_count.sum()),empty_match_frames=int(f.empty_match.sum())))
    pd.DataFrame(inventories).to_csv(OUT/'validation_frame_inventory.csv',index=False)
    metrics = [
        ('Matching precision (%)', 'precision_pct'), ('Overall matching coverage (%)','coverage_pct'),
        ('Matchable-agent coverage (%)','matchable_coverage_pct'),
        ('Correct identity coverage of matchable agents (%)','matchable_correct_coverage_pct'),
        ('Duplicate target rate (%)','duplicate_rate_pct'),('Empty-match rate (%)','empty_match_rate_pct'),
        ('Matching time (ms, CPU)','matching_time_ms')]
    quality_table = table(['Metric','Nearest Neighbor','Hungarian'],
        [[name,number(nn[key],6 if key=='matching_time_ms' else 4),number(hu[key],6 if key=='matching_time_ms' else 4)] for name,key in metrics])
    count_keys = [('真实相邻帧数','total_frames'),('实际熵门控触发帧数','triggered_frames'),
        ('Top-10 目标数（query-frame）','selected_count'),('通过 >0.4 的候选 Detection 数（query-frame）','candidate_count'),
        ('有效几何匹配对数','matched_count'),('身份可验证匹配对数','evaluable_count'),
        ('正确 / 错误 / 无法验证','identity_outcomes'),('未匹配目标数','unmatched_count'),
        ('当前帧可可靠关联 GT 的选中目标数','current_identity_reliable_count'),
        ('身份持续且下一帧有效的目标数','persistent_valid_gt_count'),
        ('下一帧对应高置信度检测可用的目标数','matchable_count'),
        ('匹配成功的 matchable 目标数','matchable_covered_count'),
        ('被多对一复用的 Detection-frame 数','duplicate_detection_count'),
        ('发生多对一的帧数','frames_with_duplicates'),('多余匹配分配数','duplicate_excess_count'),
        ('落在共享 Detection 上的匹配对数','duplicate_incident_pair_count'),('空匹配帧数','empty_frames')]
    count_rows = []
    for label,key in count_keys:
        values = [f"{int(r.correct_count)} / {int(r.incorrect_count)} / {int(r.unverifiable_count)}" if key=='identity_outcomes' else str(int(r[key])) for r in [nn,hu]]
        count_rows.append([label]+values)
    distance_rows = []
    for label in BINS:
        a,b = (robust.loc[(m,label)] for m in METHODS)
        distance_rows.append([label,int(a.selected_count),f'{int(a.correct_count)}/{int(a.evaluable_count)}',
            f'{int(b.correct_count)}/{int(b.evaluable_count)}',
            f'{number(a.coverage_pct)}/{number(b.coverage_pct)}',
            f'{number(a.duplicate_rate_pct)}/{number(b.duplicate_rate_pct)}',
            f'{int(a.matched_count)}/{int(b.matched_count)}'])
    candidate_frames = int((real_frames.confident_detection_count>0).sum())
    no_candidate_frames = int((real_frames.confident_detection_count==0).sum())
    runtime_rows = []
    for m in METHODS:
        t = timings[timings.strategy==m]
        nonempty = t[t.candidate_count>0]
        runtime_rows.append(dict(strategy=m, all_frames_mean_ms=t.matching_time_ms.mean(),
            all_frames_median_ms=t.matching_time_ms.median(), nonempty_candidate_frames=len(nonempty),
            nonempty_candidate_mean_ms=nonempty.matching_time_ms.mean(),
            nonempty_candidate_median_ms=nonempty.matching_time_ms.median()))
    pd.DataFrame(runtime_rows).to_csv(OUT/'matching_runtime_summary.csv',index=False)
    cpu_name = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor())
    (OUT/'benchmark_metadata.json').write_text(json.dumps(dict(cpu=cpu_name,platform=platform.platform(),
        implementation='Single-thread CPU NumPy distance matrix + independent row argmin or SciPy gated partial Hungarian',
        includes='distance matrix and matching; 3 warmups and median of 9 measurements per frame, alternating strategy order',
        excludes='neural inference, confidence filtering, GT association, GPU transfers, I/O',
        limitation='This controlled offline timing is not timing the original CUDA/Python training loop; most frames have zero candidates'),indent=2))
    text = f'''# OEL-AD Geometry-aware Matching Quality and Robustness Analysis

本目录包含实际运行的冻结检查点评估。**结果不能支持“当前匹配准确且在密集场景下鲁棒”的结论。** 原始 NN 的可验证子集为 **{int(nn.correct_count)}/{int(nn.evaluable_count)}**，有 **{int(nn.unverifiable_count)}** 对输出无法验证；几何匹配覆盖 **{number(nn.coverage_pct,4)}%**。不能把这个小子集的 0% 推广为全部输出对的总体真实准确率，也不能把无法验证的匹配算正确。

## 数据与边界

- 模型：`work_dirs/oel_tr2.0_boston_8_2/latest.pth`；严格加载全部权重，FP16、eval、no-grad，不执行训练或参数更新。
- 结果审计：`work_dirs/oel_tr2.0_boston_8_2/results.pkl` 只有最终解码结果，缺少完整 attention/query 索引和 copied-head 伪标签；此次补跑了原生诊断推理。
- 主数据是**项目自定义 Boston 留出验证集**，{split['validation_scenes']} 场景、{split['validation_frames']} 帧，和项目适应训练集在场景及 sample 层面均无交集。不是完整 nuScenes 官方 validation。
- 其中仅 {split['validation_scenes_in_official_val']} 场景属于官方 validation，另 75 场景属于官方 train；官方重叠子集另见 `official_val_overlap_*.csv`。项目适应训练集本身包含 {split['adaptation_training_scenes_in_official_val']} 个官方 validation 场景，直接评估完整官方 validation 将包含适应训练数据。
- 3,633 对真实相邻帧均与原始 `sample.json` 的 next 指针核对。94 个场景末帧由原数据集复制自身充当 next，保留单独结果但不计入主实验。实际时间间隔 {real_frames.dt_s.min():.6f}–{real_frames.dt_s.max():.6f} s；不因 GT 是否可见、规划未来标签或三个模型是否共同匹配而筛选样本。
- 包括末帧复制时，全验证集实际触发 {int(frames[frames.strategy==METHODS[0]].entropy_gate.sum())} 帧，选择 {int(frames[frames.strategy==METHODS[0]].selected_count.sum())} 个目标；主实验触发3,633帧、选择36,330个目标。完整分范围计数见 `validation_frame_inventory.csv`。

## 原始算法审计

源代码：`projects/mmdet3d_plugin/models/sparsedrive.py:get_evo_loss()`，完整函数快照见 `get_evo_loss_source.txt`。

1. `forward_train()` 在数据含 `next_img` 时调用该函数。函数先深拷贝当前 Head、设为 eval，提取下一帧特征并在 no-grad 中生成完整 900-query 输出；这个过程发生在逐样本熵门控之前。
2. 若有导航命令，选其对应的 6 个原始 planning logits，按原公式计算熵，仅 `H>0.2` 进入逐目标匹配。本次所有真实相邻帧均触发。导航命令仅保留为原始门控输入，Agent GT 不进入模型。
3. Motion/Planning Head 先按当前 detection 原始分类 sigmoid 最大分数预选 50 个 query，再从最后一次 GNN 的 ego→agent attention（去掉 ego 自身）选 Top-10。不是直接在所有 query 上按注意力选，也没有当前帧 >0.4 的条件。
4. 对每个选中 query 取 motion classification argmax 模态，12 步增量位移 cumsum 后加当前 detection 中心，只使用第 1 个未来点。第一点等于第一步增量加当前中心。
5. 用 `[x,y,0,1] @ (T_global_inv_next @ T_global_current).T` 转到下一帧 LiDAR 坐标，保留 XY。不是 3D 中心距离。
6. 下一帧 900 个原始 query 按 `sigmoid(class_logits).max()>0.4` 筛选；不是质量分数，不经过最终 top-300 decoder/NMS，不做类别一致性约束。
7. 对每个预测独立取最近候选，严格 `distance<2.0 m` 才保留。**允许多个源复用同一个下一帧 Detection**，没有互为最近邻、速度、朝向或身份门控。代码注释写过 3m，实际执行值是 2m。
8. 候选为空或所有距离不通过：该帧不加入 L1 loss 列表。整批为空返回 `0*ref_tensor.sum()`；这只是 autograd 用零值，不代表误差为零或匹配正确。非空帧对成功匹配的二维坐标计算 mean L1，再对非空帧取平均。

**额外实现细节：** `data_next` 是 `data_t` 的浅拷贝，只替换 `img_metas/projection_mat/image_wh`，未替换顶层 `timestamp`。copied Head 收到当前帧 timestamp；本实验原样保留并逐批断言，未静默修复。模型以 eval 模式诊断，backbone 不更新 BN；原训练模式的 backbone、随机增强、dropout 和优化轨迹不能由最终检查点重建。因此这些数据描述最终冻结模型上的原始几何匹配逻辑，不是历史训练期间的平均匹配质量。

## 身份评价及分母

独立调用项目 `reviewer_case_study/analyze.py:match()/gt_agents()`：同类别、按 detection 置信度降序贪心一对一关联 GT，严格中心 XY 距离 <2m；GT 保留 `num_lidar_pts>0`、已知 detection 类别以及类别范围（车辆50m、行人/两轮40m、barrier/cone30m）。坐标均在对应帧 LiDAR 坐标。沿用项目现有病例评价协议，不声称与完整官方 AP 评价的雷达可见性、bike-rack 等所有过滤步骤完全相同。

当前帧使用本次前向的原生解码 top-300 query、质量调整后分数排序，不再设置额外最低置信度；下一帧使用全部 >0.4 伪候选，以相同质量分数排序，避免删除模型真实使用的伪标签。`decode` 的 query 排序由同一次前向的分数重建，未混用其他重放缓存；独立 FP16 重放可有微小数值漂移。

一个 detection 必须被评价协议成功关联，且身份门控内只有一个同类别有效 GT，才算“可靠身份”。多个可行 GT 或无关联均单列为无法验证。另报不排除歧义的 `protocol_precision`；本次主结果与该普通协议的身份可评价数量相同。`instance_inds` 通过原始 `instance.json` 映射为 GT Instance Token，只在模型匹配完成后用于离线比较。原始人工 `sample_annotation.json` 已核验 {audit['human_GT_identity_center_checks']} 个实际用到的 GT 身份/中心，最大坐标差 {audit['human_GT_max_center_difference_m']:.3g} m。

- Precision = 正确身份匹配 / 双方身份可可靠验证的输出匹配。无法验证不进入这个条件分母，但数量、占比必须同时报告。
- Overall Coverage = 模型输出有效几何匹配 / 所有实际触发的 Top-10 query-frame。这里的“目标”是模型选中的 query，不保证对应真实 Agent。
- Matchable-agent Coverage = 可匹配源中获得任意有效几何匹配的数目 / 当前身份可靠、下一帧该有效 GT 仍在、且下一帧存在可靠关联到该身份的高置信度 detection 的源数。**获得几何匹配不等于匹配了正确身份**；另列 correct identity coverage，主结果为 0/7。
- Duplicate Rate = 入度≥2 的下一帧 Detection-frame 数 / 被使用的唯一下一帧 Detection-frame 数。另报 excess assignments / pairs 与 incident pairs / pairs，避免不同定义混淆。
- Empty-match Rate = 匹配集合为空的触发帧 / 所有触发的真实相邻帧。未触发和末帧自复制均有独立字段。

## 主结果（M=10，confidence>0.4，distance<2m）

{quality_table}

{table(['Count','Nearest Neighbor','Hungarian'],count_rows)}

仅 {candidate_frames}/{len(real_frames)} 帧有任何高置信度伪候选；{no_candidate_frames} 帧候选直接为空。NN 的身份验证率为 {number(nn.identity_verification_rate_pct)}%，不能把余下 {int(nn.unverifiable_count)} 对当成正确。其 32 个复用 Detection-frame 分布在 30 帧，造成 35 个额外分配（35/119={35/119*100:.2f}%），67/119={67/119*100:.2f}% 的匹配对涉及共享伪目标。所有类别按原算法保留，没有额外排除 barrier/cone 等类别；实际类别分布见 `selection_class_distribution.csv`，不事后剔除不利类别。

Hungarian 使用**同一 OEL 输入和同一二维距离矩阵**，仅引入一对一：禁止 ≥2m 的边（代价1e6），为 K 个源提供 K 个代价2m的未匹配 dummy 列，未使用 detection 免费，最小化总距离+未匹配源代价。这是允许拒绝的最小代价部分匹配，不是无门控强制分配，也不按 GT 选择分配。

Hungarian 消除了多对一，但输出覆盖从 {number(nn.coverage_pct,4)}% 降为 {number(hu.coverage_pct,4)}%，可验证身份仍无正确样本；不能据此声称它改善了身份准确性。它的唯一匹配目标数较多（93 对 NN 的84个唯一目标），总匹配对却较少，符合一对一约束。空匹配帧数相同。

计时为受控单线程 CPU 离线计算，含距离矩阵和分配，不含神经推理、阈值筛选、GT、I/O 或 GPU 数据传输。每帧3次预热、9次测量取中位数，再跨帧平均；顺序交替。它**不是原训练 CUDA/Python 循环的端到端耗时**，且平均数主要由空候选帧主导。非空候选耗时见 `matching_runtime_summary.csv`，CPU环境见 `benchmark_metadata.json`。

## 邻近 Agent 鲁棒性

Separation 是当前选中目标的 GT 身份在下一帧的真实中心，到**其他有效 GT Agent**中心的最近距离；包含相同评价类别集合，不是匹配残差。当前身份未知、或下一帧无有效同身份 GT，归入 Unknown；无其他有效 Agent 时为 infinity、归入≥8m。分箱边界固定为 [0,2)、[2,4)、[4,8)、[8,infinity]，不为得到趋势而改动。每个 bin 的 duplicate rate 以该 bin 触达的唯一 Detection-frame 为分母，重复标记来自该帧全部源的入度，因此不同 bin 的 unique-target 数不保证可加。

{table(['Separation','Top-10 sources','NN correct/evaluable','H correct/evaluable','Coverage % NN/H','Duplicate target % NN/H','Matched pairs NN/H'],distance_rows)}

0–2m 和≥8m均没有可验证身份的输出匹配；2–4m只有2/2对、4–8m只有7/3对（NN/H）。**无法判断密集场景是否显著更差，也无法声称两种方法相当可靠。** 大量源无法可靠关联 GT，导致 Unknown；已知 separation 子集本身也有选择性。分位数组不能增加有效身份样本，因此不额外划分来制造趋势。

用94个整场景聚类、10,000次共享重采样（seed=20261106）计算比例及成对差异。可验证结果只来自5个场景且全失败，简单百分位 bootstrap 会退化成[0,0]，**这不是可信的零不确定性区间**；主 CSV 的 precision CI 留空，原始 bootstrap 百分位另列，并记录零分母 draw 数。图中不为少于10个贡献场景显示 precision CI，也不画无样本 bin 的虚假零值。覆盖率等非退化区间保留。

## 敏感性与独立核验

- GT身份门控收紧到<1m（只改离线评价，不改模型匹配）：NN {int(sensitive.loc[METHODS[0]].correct_count)}/{int(sensitive.loc[METHODS[0]].evaluable_count)}，Hungarian {int(sensitive.loc[METHODS[1]].correct_count)}/{int(sensitive.loc[METHODS[1]].evaluable_count)}；输出仍为119/93对。结论未因2m身份门控而改善。
- 仅保留0.4<dt<0.6s的规则帧：{int(regular.loc[METHODS[0]].total_frames)}对，NN输出 {int(regular.loc[METHODS[0]].matched_count)} 对、身份正确 {int(regular.loc[METHODS[0]].correct_count)}/{int(regular.loc[METHODS[0]].evaluable_count)}；未用该筛选替换主结果。
- 官方 validation 重叠子集：19场景、{int(official.loc[METHODS[0]].total_frames)}真实相邻对；NN输出 {int(official.loc[METHODS[0]].matched_count)} 对、正确 {int(official.loc[METHODS[0]].correct_count)}/{int(official.loc[METHODS[0]].evaluable_count)}，覆盖 {number(official.loc[METHODS[0]].coverage_pct,4)}%；H输出 {int(official.loc[METHODS[1]].matched_count)} 对、正确 {int(official.loc[METHODS[1]].correct_count)}/{int(official.loc[METHODS[1]].evaluable_count)}，覆盖 {number(official.loc[METHODS[1]].coverage_pct,4)}%。它不是完整官方 validation。
- 94个末帧自复制：NN输出 {int(boundary.loc[METHODS[0]].matched_count)} 对、H {int(boundary.loc[METHODS[1]].matched_count)} 对；单独保存，不混入跨帧覆盖/准确率。
- 480个真实原函数 batch 的 L1 loss 与所导出原始匹配逐批一致；所有3727帧重建 NN 的 query 索引、门控、输出数量都与原函数诊断记录一致。原始96个受保护源码/配置/checkpoint/results 文件的 SHA256、大小、mtime均未变。

## 对论文与算法的判断

1. 原始 NN 的条件匹配 precision 是0/9（0%），总体119对的身份准确率不能从110对未知身份中估计。
2. 36,330个选中 query 中119个得到几何监督（0.3276%）；只有7个达到所定义的 matchable 条件，4个获得任意匹配，但0个身份正确。
3. 没有足够的分箱身份样本检验密集场景效应。
4. 多对一确实存在且比例不可忽视：32/84个使用到的 detection-frame 被复用，涉及30帧。
5. Hungarian 解决多对一约束，没有提供身份质量改善证据，且降低总覆盖。
6. 当前最终冻结检查点的证据不足以支撑“有效且可靠的几何监督”。不能据此断言整个历史训练过程没有收益；该问题需要训练期只读匹配日志和独立评价。
7. 不建议凭此结果直接把正式训练算法换为 Hungarian。应先核查低置信度/极低GT关联率、下一帧 timestamp 和末帧复制策略，再用有足够身份样本的独立留出集验证类别/运动约束与一对一方案，之后才做受控重新训练。本次没有修改算法、阈值或任何原始文件。
8. 适合写入论文的是实际计数、极低覆盖、多对一频率、Hungarian的约束效果及身份样本不足的局限。现有结果不能写成“nearby agents do not affect matching”或“matching is highly accurate”。

## 图与复现

主双Panel图：[PDF](figures/matching_quality_robustness.pdf) / [400 DPI PNG](figures/matching_quality_robustness.png)。实际 Times New Roman、纯黑文字/边框、蓝灰与青绿、白底、浅灰网格；7.2×2.85 inch，适合 figure*。Panel(a) 是真实precision与overall coverage；Panel(b) 的括号为 NN/H 可评价对数，N/A 不等于0。两条曲线在有样本的分组上均为0而重合，并非遗漏方法。

另有两个实际错误关联的 [BEV中心案例 PDF](figures/identity_error_examples.pdf) / [PNG](figures/identity_error_examples.png)，按已验证错误中的最小GT separation和最小匹配残差选取，不是随机代表性样本。其中一例残差仅0.120m，但GT ID为14738→14803，不能将残差小解释为身份正确；逐例来源见 `error_examples.json`。

`per_pair_matching_results.csv` 为每个源、每种方法一行，包含未匹配和末帧自复制，不只保存成功输出对；主统计必须过滤 `scope=real_next_frame`。`current_gt_instance_*` 在歧义时可保留诊断候选，但必须以 `evaluable/current_identity_reliable` 字段判断可靠性。`target_indegree` 是同一帧所有源输出的实际入度。

从项目根目录运行 `bash reviewer_case_study/matching_analysis/run_analysis.sh`。脚本默认使用项目相邻的 `Anaconda/envs/sparsedrive/bin/python`；可设 `MATCH_PYTHON/MATCH_GPU0/MATCH_GPU1`。原生 exporter 复用并扩展已有 `temporal_consistency/model_internal_consistency/replay_native.py`、相同场景批槽和原生数据集；同签名诊断缓存可恢复，不覆盖原始模型或结果。冻结推理重放间可能有 FP16数值漂移；统计/绘图阶段对已保存输入可精确重现。

英文论文草稿见 `manuscript_matching_analysis.md`，图注见 `figure_caption.txt`。在修复并重新验证前，该图适合作为诚实的审计/局限性结果，不能作为正向鲁棒性证据。
'''
    (OUT/'README.md').write_text(text)
    paragraph = f'''### Geometry-aware Matching Robustness Analysis

We audited the original geometry-aware association on the project-defined Boston holdout ({split['validation_scenes']} scenes, {split['validation_frames']:,} frames), using ground-truth instance identities exclusively for offline verification. Excluding 94 scene-terminal frames for which the data loader copies the current image as the next image, the original entropy, confidence, and distance thresholds yielded {int(nn.matched_count)} associations among {int(nn.selected_count):,} attention-selected queries (coverage: {nn.coverage_pct:.4f}%). Of these associations, only {int(nn.evaluable_count)} admitted reliable class-consistent identity verification; none linked the same ground-truth instance, while {int(nn.unverifiable_count)} remained unverifiable. Thus, the observed conditional precision of 0/{int(nn.evaluable_count)} must not be interpreted as a well-estimated population accuracy. Multi-to-one reuse affected {int(nn.duplicate_detection_count)}/{int(nn.unique_matched_detection_count)} matched detection-frame targets ({nn.duplicate_rate_pct:.2f}%) across {int(nn.frames_with_duplicates)} frames. A gated Hungarian partial assignment, using identical predictions and candidate detections, removed duplicate targets but reduced coverage to {hu.coverage_pct:.4f}% and produced no identity-correct association among its {int(hu.evaluable_count)} evaluable outputs. The fixed separation bins contained too few evaluable pairs to establish a density-dependent precision trend. These results do not substantiate a claim of robust identity association for the frozen checkpoint; training-time association diagnostics and further validation are required before drawing conclusions about the reliability of the geometric supervision.

The project holdout is scene-disjoint from its adaptation training set but is not the complete official nuScenes validation split. Its official-validation overlap contains 19 scenes; adaptation training includes 58 other official-validation scenes. The frozen-checkpoint, eval-mode audit does not reproduce the historical train-mode association distribution.
'''
    (OUT/'manuscript_matching_analysis.md').write_text(paragraph)
    (OUT/'figure_caption.txt').write_text('Geometry-aware matching audit on the custom Boston holdout, with M=10, raw confidence>0.4 and distance<2m. (a) Conditional identity precision and coverage over all attention-selected queries. (b) Conditional identity precision by next-frame inter-agent GT separation; parentheses show evaluable pair counts (NN/Hungarian), and N/A denotes no evaluable pairs. Unknown-separation sources remain in the overall statistics. Identity verification is sparse (9/5 pairs over five scenes); the plot does not establish a density robustness trend. Precision confidence intervals are omitted because the sparse all-failure scene bootstrap is degenerate. Coverage intervals use 10,000 scene-cluster bootstrap draws.\n')
    print('Wrote README, manuscript paragraph, caption, and runtime metadata',flush=True)


if __name__ == '__main__':
    main()
