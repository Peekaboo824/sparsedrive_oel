# Boston Snow-Mid Visual Domain Shift：四组实验完整报告

报告整理日期：2026-11-23 09:52:20 UTC+08:00（北京时间，UTC+8）。

本报告汇总 **Clean → Boston Snow-Mid** 的四组已完成实验：Zero-shot、Planning + Map + 0.5×Evo、Planning + Map（Evo 权重为 0），以及全部原生损失（Dynamic 关闭）。数值均读取实际评测 JSON，不包含 Fog 或其他视觉扰动结果。三组目标域训练的 Runner 最终计数均为 **13,060**，未触发原生早停；最终完整模型和 Optimizer 的有限性、严格加载检查均已通过。

**主要观察：Planning + Map + 0.5×Evo 的各时域 L2 最低；Evo=0 的平均预测碰撞率最低。全损失没有取得最低 L2。全损失组另有训练期数值精度修复和多次中断续训，不能把四组差异完全归因于损失项这一单一变量。**

## 1. 数据版本、场景划分与隔离

- nuScenes 版本：`v1.0-trainval`；数据目录：`/vepfs-mlp2/c20250505/240906016/jjy/Datasets/nuscenes/data`。
- 官方 Training Split 为 700 Scenes / 28,130 Samples；按 Scene 固定划分为 Source 350 / 14,078 和预留 Target 350 / 14,052。
- 划分 seed=42：按精确地理位置 × description 光照标签 × description 天气标签分层 5:5 抽样，奇数 strata 使用固定种子打破平局。没有用 Validation 模型性能选择场景。
- Clean 指未人工添加 Snow 等视觉扰动，不表示原始 nuScenes 场景一定晴朗或白天。description 为自由文本，没有校准的天气/光照字段；没有关键词时记为 unspecified，不解释成 day/clear。完整 Source/预留 Target 各有 night 标签 42 Scenes、rain 标签 69 Scenes。

| 集合 | Scene 数 | Sample 数 | 地域 | 图像用途 |
|---|---:|---:|---|---|
| Clean Source 预训练 | 350 | 14,078 | Boston 195；Singapore 155 | 原始 Clean 图像 |
| 预留 Target（完整半区） | 350 | 14,052 | Boston 195；Singapore 155 | 本次仅使用 Boston 子集 |
| Boston Snow Target 适应集 | 195 | 7,840 | Boston-seaport | 47,040 张六路 Snow 图像 |
| Boston Snow Validation | 77 | 3,090 | Boston-seaport | 18,540 张六路 Snow 图像 |
| 官方完整 Validation | 150 | 6,019 | Boston 77；Singapore 73 | 始终不用于训练；本报告只评测 Boston 子集 |

Boston Target 严格按 `official_boston_train_scenes - actual_source_pretraining_scenes` 构造。Source 中的 Singapore 155 Scenes 分别为 onenorth 74、queenstown 45、hollandvillage 36。

隔离结果：Source∩Target=0，Source∩官方 Validation=0，Target∩官方 Validation=0。实际 Source 集合由两个预训练阶段的 Checkpoint 内配置、Source PKL SHA256、Scene JSON 与训练日志共同核查，并非按权重文件名推测。

所有同 Scene 样本及物理传感器引用保持同集合；按 Scene 过滤已有 Annotation PKL，不按帧随机切分。除相机路径及跨工程解析的物理路径外，数值、GT、相机内外参、Ego Pose 和时间戳逐样本比较不变。数据时序审计检查：

- Target prev/next 边 15,290 条，195 个完整 Scene 连续块；Validation 边 6,026 条，77 个连续块。
- 扫描 sample_data 2,631,083 条，核查 171,675 个唯一传感器物理路径；Agent prev/next 边 875,948 条均保持 Scene 闭合。
- Target Sweeps 引用 76,426，Validation Sweeps 引用 30,122；相机参数有限性、Agent/ego 轨迹标签形状检查通过。
- 当前帧与 next 分支均读取 Snow 路径，六路相机齐全；StrictSnowImageLoader 缺图直接报错，不回退 Clean。Scene 末帧复制当前帧作为 next 的原生逻辑保留。

数据及划分文件：

- Source PKL：[source_clean_train.pkl](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/annotations/source_clean_train.pkl)。
- Target PKL：[target_boston_snow.pkl](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/annotations/target_boston_snow.pkl)。
- Validation PKL：[validation_boston_snow.pkl](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/annotations/validation_boston_snow.pkl)。
- Source 场景：[source_pretraining_scenes.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/data_splits/source_pretraining_scenes.json)；Target 场景：[target_boston_scenes.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/data_splits/target_boston_scenes.json)；Validation 场景：[validation_boston_scenes.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/data_splits/validation_boston_scenes.json)。
- 原始完整标注：`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/data/infos/nuscenes_infos_train.pkl`、`/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/data/infos/nuscenes_infos_val.pkl`。
- 隔离审计：[data_isolation.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/data_isolation.json)；传感器/时序审计：[temporal_sensor_audit.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/temporal_sensor_audit.json)；分层统计：[split_statistics.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/splits/split_statistics.json)。

## 2. 共同 Clean Source 初始化

四组使用同一完整 Clean Source SparseDrive Stage 2 模型。Zero-shot 直接评测该模型；三组适应实验首次启动均从它加载模型参数并新建目标域 AdamW / Scheduler。全损失实验后续恢复的是其自身 Target 训练 Checkpoint 和 Optimizer，不是重新加载 Source Optimizer。

| 项目 | 记录 |
|---|---|
| Source Stage 1 最终 Checkpoint | `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/recoveries/map_matching_fp32_20261115/checkpoints/stage1/iter_21900.pth` |
| Source Stage 2 共同初始化 | `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/recoveries/stage2_amp_fp32_20261115/checkpoints/stage2/iter_2930.pth` |
| Source Stage 1 / Stage 2 Runner 计数 | 21,900 / 2,930 |
| Source Annotation SHA256 | `444af13d408c097f9a37d4033bfe57a9ce585e7ad10d6fa3b6e2aae859dc97a0` |
| Source Stage 2 Checkpoint SHA256 | `00af7b5403662a6b160cf04e608456d086f2647db9230925cf7284029caa4eeb` |

源域预训练未使用本次 Target/Validation Scenes 完成任务训练。源域报告记录的图像骨干初始化为公开 torchvision ImageNet-1K ResNet50，文件 `sparsedrive_oel_code/ckpt/resnet50-19c8e357.pth`，记录来源 `https://download.pytorch.org/models/resnet50-19c8e357.pth`，SHA256=`19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097`；本次报告整理不重新下载该权重。实际最终预训练配置和日志证据以 data_isolation.json 中 source_records 为准。

## 3. Snow 扰动生成与复现

| 项目 | 实际设置 |
|---|---|
| 算法 | 本地未修改 RoboBEV `Snow.corrupt_func` → ImageCorruptions snow |
| 等级 | Snow-Mid，对应 severity=2 |
| Snow 参数 | `(0.2, 0.3, 2, 0.5, 12, 4, 0.7)` |
| 输入/输出 | 全分辨率 1600×900，六路相机；之后由原 SparseDrive 流水线处理为 704×256 |
| 随机数 | base seed=0；每图为 SHA256(`"0:" + camera/basename`) 前 4 字节的大端整数 |
| 通道与编码 | BGR，沿用 RoboBEV `to_rgb=False` 的生成约定；cv2.imwrite 默认 JPEG |
| 固定图像总数 | 65,580 = Target 47,040 + Validation 18,540 |
| 图像目录 | `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/corruptions/Snow/mid` |
| RoboBEV 算法 SHA256 | `251c4d0f68443f4a4ac899059165049f4ef7083cd2ef663da08441720d468bd4` |
| 生成实测耗时 | 0 h 36 min 37 s，48 workers |

只离线生成一次扰动，四组复用同一份固定图片与相同 PKL，不重新采样 Snow，不修改 Clean 图像、标定、车辆状态或 GT。65,580 张图像均完成尺寸/解码/路径/哈希检查，算法文件哈希保持不变。

生成入口：[generate_snow.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/scripts/generate_snow.py)；记录：[snow_generation.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/snow_generation.json)；完整性：[snow_integrity.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/snow_integrity.json)。

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad
source scripts/env.sh
"$PYTHON" scripts/generate_snow.py --workers 48
```

上面是生成方式记录；已完成的固定数据无需再次生成。六路真实图像对照：

- [Target Clean / Snow 六路对照](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/target_boston_six_camera_comparison.jpg)。
- [Validation Clean / Snow 六路对照](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/validation_boston_six_camera_comparison.jpg)。

## 4. 四组优化目标与实际梯度范围

| 组别 | 实际参与优化的损失 | 说明 |
|---|---|---|
| Zero-shot | 无 Target 梯度更新 | 直接使用 Clean Source Stage 2 |
| Planning + Map + 0.5×Evo | Map 12 项 + Planning 3 项 + 加权 Evo 1 项 | 16 个返回标量；Dynamic 关闭 |
| Planning + Map，Evo=0 | 相同返回结构，Evo 项梯度严格为 0 | 保留 Evo 原始前向及 BN/RNG/时序副作用 |
| 全部原生损失，Dynamic 关闭 | Detection 24 + Prediction 2 + Map 12 + Planning 3 + DenseDepth 1 + Evo 1 | 6 类、43 个返回标量，Evo 外层权重 0.5 |

基准的原生 `SparseDriveHead.loss` 会计算 Detection GT Loss，但 `losses.update(loss_det)` 被注释；Motion GT Loss 计算后未汇总；DenseDepth Loss 汇总被注释。因此不能写成“训练完全不读取感知/预测 GT”；准确表述是它们没有作为这些基准的直接损失项加入 backward。Target Map GT 和车辆实际轨迹/状态监督在基准中使用，故不是完全无监督目标域训练。

全损失组仅恢复原有三处损失汇总：

1. `projects/mmdet3d_plugin/models/sparsedrive_head.py`：`losses.update(loss_det)`。
2. `projects/mmdet3d_plugin/models/motion/motion_planning_head.py`：`loss.update(motion_loss)`。
3. `projects/mmdet3d_plugin/models/sparsedrive.py`：`self.depth_branch.loss(depths, data["gt_depth"])`。

这些恢复会新增 Target 检测框、Agent Future Trajectory 及 LiDAR Depth GT 的显式监督；与 Planning + Map + Evo 的监督范围不同。Evo 自身的伪目标仍来自下一帧模型预测，未将人工感知 GT 换作 Evo 目标。

原生损失权重：

| 损失族 | 原配置权重/形式 |
|---|---|
| Detection | Focal classification ×2；Box L1 ×0.25；Centerness/Yawness 默认 ×1；6 级 decoder，共 24 项 |
| Prediction | Agent motion classification / regression 各 ×0.2，共 2 项 |
| Map | Classification ×1；LinesL1Loss ×10，beta=0.01；6 级共 12 项 |
| Planning | Classification ×0.5；Trajectory L1 ×1；Ego status L1 ×1，共 3 项 |
| DenseDepth | 原生 Depth Loss ×0.2 |
| Evo | 原代码 L1，外层 ×0.5；Evo=0 组仅将外层系数设为 0 |
| Dynamic | `enable_dynamics_loss=False` 且 `lambda_dyn=0`；无梯度贡献 |

没有另外设置六个损失族的统一权重。总 Loss 由原 MMDetection BaseDetector._parse_losses 对返回字典中含 loss 的键求和；分项已包含各自内部权重，不重复乘一次。全损失测试确认总 Loss 对 43 个返回标量的导数均为 1，六族各自产生非零且有限的参数梯度。Detection DN / temporary DN groups 保持 0。

Evo 机制按现有代码保留：Planning entropy>0.2 只筛选 Evo 样本，其他已启用监督项不被该阈值关闭；Ego-Agent Attention Top-10；下一帧预测置信度>0.4；Ego-motion compensation；最近邻匹配距离<2m；无匹配使用 `0 * ref_tensor.sum()` 保留计算图。这里是 L1 实现，不替换为论文描述的 Smooth-L1。

原生 state isolation 是 `deepcopy(head).eval()` + no_grad；共享 Backbone 在下一帧伪标签分支仍处于 train，会更新 BN 并消耗 RNG。next 分支仅替换原实现中的图像/metas/projection/image_wh，timestamp/ego_status/command 的原有行为保留。不宣称全网络 BN/RNG 完整隔离。

Evo=0 梯度证据：raw Evo=0.363866，raw gradient norm=36.500924；weighted Evo=0，weighted gradient norm=0；Planning+Map gradient norm=335.514190。这是独立验证样本的观测值，不是全程平均或正式训练指标。
验证记录：[zero_evo_gradient_test.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/reports/zero_evo_gradient_test.json)；六族梯度记录：[gradient_test.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/gradient_test.json)。

## 5. 共同训练超参数与最终有效配置

| 项目 | 实际设置 |
|---|---|
| GPU / Batch | 2 GPUs；每卡 6；Global Batch=12 |
| Optimizer | AdamW，base LR=5.625e-5，weight_decay=0.001 |
| Backbone LR | base LR ×0.1；日志首组 LR 可能为该 Backbone 组，不代表 base LR 改小 10 倍 |
| Gradient clipping | max_norm=25，norm_type=2 |
| Schedule | CosineAnnealing，min_lr_ratio=0.001 |
| Warmup | Linear 500 iterations，ratio=1/3 |
| Epoch / Iteration | 20 个名义 Epoch；floor(7,840/12)=653 iterations/epoch；最大 13,060 |
| Training seed | 0，`--deterministic` |
| AMP | 原生 FP16，固定 loss_scale=32 |
| 原生早停 | window_size=1600，patience=3200，threshold=0.0007；三组完成任务均未触发 |
| DataLoader | workers_per_gpu=3，with_seq_flag=True，sequences_split_num=2，keep_consistent_seq_aug=True |
| Checkpoint | 每 500 步，max_keep_ckpts=2，save_optimizer=True，另保存完整最终模型 |
| Validation | 训练使用 `--no-validate`，最终独立评测；不根据 Validation 重选 Scene 或调训练配置 |

原入口最初实际为 2×3/global6；本报告三组最终任务均采用用户明确授权后的 2×6/global12。Batch 增大改变更新次数、BN 统计和 warmup/早停对应的数据量，不把早期 Batch6 尝试混入最终结果。
根目录早期 `configs/snow_boston_oelad.py` / restart 配置不是本次最终主实验配置；请以以下文件为准：

- Planning + Map + 0.5×Evo：[snow_boston_oelad_batch12_20261119_074401_456567.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/profiles/batch12/configs/snow_boston_oelad_batch12_20261119_074401_456567.py)。
- Evo=0：[train_evo0.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/configs/train_evo0.py)。
- 全损失最终续训：[train_all_losses.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/configs/train_all_losses.py)。
- 四组共同评测配置：[snow_boston_validation.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/configs/snow_boston_validation.py)。

## 6. 完成状态、数值修复与时间口径

| 组别 | 最终 Runner 计数 | 早停 | 耗时记录 | 范围 |
|---|---:|---|---|---|
| Planning + Map + 0.5×Evo | 13,060 | 否 | 6 h 40 min 17 s | 最终完整正式训练 |
| Planning + Map，Evo=0 | 13,060 | 否 | 6 h 40 min 44 s | 完整正式训练 |
| 全损失，Dynamic 关闭 | 13,060 | 否 | 5 h 42 min 11 s | 仅最后从 native iter 3499 开始的续训段 |

全损失的恢复过程与边界：

- 初始全损失任务在约 1,821 步之后遇到 Map Hungarian 非有限匹配代价。保留原公式与权重，将 Map matching cost 在 autocast 外以 FP32 计算；不会用 nan_to_num 掩盖无效输入。
- 后续观察到输入 Map scores 本身非有限；训练时 FPN 改为 FP32，评测时 FPN 仍走原有分支。Snow 故障瞬间的 batch 未保存，旧权重 50 批回放未复现真实训练故障，故不能像 Fog 已捕获的实际张量那样断言 Snow 根因已被逐样本确认。
- 另一退出来自额外审计把非有限梯度当作致命错误；原生 GradScaler 本应安全跳过 optimizer.step。最终只修正额外审计：必须验证 step 确实未调用、模型/BN buffers/AdamW 状态均有限，才允许原生继续；不改 AMP scale、Optimizer 或损失。
- 最终续训加载 `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/fpn_fp32_20261120_094500/checkpoints/train/iter_3500.pth` 的完整模型、AdamW、AMP scaler 和原生迭代状态；native meta.iter=3499，对应标称 3500 步 Checkpoint。
- 原生恢复不完整序列化 sampler/RNG/temporal queue/早停窗口历史，不能宣称与未中断运行逐位等价。
- 最后续训段含 9,557 次成功优化更新和 4 次全局 AMP 安全跳步。两 rank 汇总显示 8 次 skip / nonfinite-gradient 记录，是 4 次全局事件 ×2，不是 8 次全局更新。
- 5 h 42 min 11 s 不是全损失实验从首次启动到结束的总用时；现有完成 JSON 未汇总所有失败/诊断/重复训练段，因此本报告不补造完整累计用时。

最终三组权重均包含 Optimizer，严格加载成功，模型和 Optimizer 浮点张量全部有限。前两组正式训练均无非有限梯度记录；全损失组的 4 次全局跳步为经过验证的原生安全机制。所有旧权重、日志和评测结果在各自实验目录独立保存，全损失最后完成检查确认 259 个前序结果文件未改变。

证据：[amp_policy_test.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/amp_policy_test.json)（合成策略测试，不是 SparseDrive 性能数据）、[recovery_validation.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/recovery_validation.json)、[preservation_check.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/preservation_check.json)。

## 7. 验证集与指标定义

四组都使用同一 Boston Snow Validation：77 Scenes、3,090 Samples，同一份 Annotation SHA256 与同一份 planning_eval.py 内容。Source/Target/Validation 不交叉；评测不执行目标域适应或 optimizer 更新。

- Validation PKL SHA256：`62a5ef6023537e2ef9d7387afefb8c823c5b5922e8714e0a4f686eee179a1e89`。
- 原生规划评测代码 SHA256：`525d5047be0ef83aa271c23e46591b939d629e42dd5210ce30662597b220af52`。
- 原代码会剔除 3 s GT 不完整的样本；因此 3,090 是验证集总样本数，不应误写成所有样本都进入最终规划指标分母。
- L2 单位 m。表内 1/2/3 s 是从 0.5 s 起累计至该时域的平均，不是只取该终点；Average 再对 1/2/3 s 三项求平均。
- `obj_box_col` 是模型预测 ego box 的碰撞，排除该时间步 GT ego box 本身碰撞的情况；本报告用于模型比较的 Collision Rate 指它。
- `obj_col` 是 GT 轨迹盒碰撞参考，不是模型预测碰撞，也不能用来表示模型随适应而改善。
- GT 碰撞几何、Ego box 与原有 0.5 m heading offset 逻辑均沿用评测代码；未改碰撞阈值、未跳过异常预测、未根据指标调 Split。
- 没有通过论文原文独立确认其碰撞术语；这里明确按代码 key 报告，不将 obj_col 与 obj_box_col 混写。

## 8. 四组完整结果

### 8.1 Planning L2（m，越低越好）

| 模型 | 1 s | 2 s | 3 s | Average |
|---|---:|---:|---:|---:|
| Zero-shot | 0.4208 | 0.8154 | 1.3316 | 0.8560 |
| Planning + Map + 0.5×Evo | 0.2751 | 0.5275 | 0.8697 | 0.5574 |
| Planning + Map（Evo=0） | 0.2831 | 0.5467 | 0.8969 | 0.5756 |
| 全部原生损失（Dynamic 关闭） | 0.2901 | 0.5528 | 0.9024 | 0.5818 |

### 8.2 Collision Rate：obj_box_col（%，越低越好）

| 模型 | 1 s | 2 s | 3 s | Average |
|---|---:|---:|---:|---:|
| Zero-shot | 0.114 | 0.266 | 1.002 | 0.461 |
| Planning + Map + 0.5×Evo | 0.000 | 0.048 | 0.419 | 0.155 |
| Planning + Map（Evo=0） | 0.000 | 0.029 | 0.330 | 0.119 |
| 全部原生损失（Dynamic 关闭） | 0.000 | 0.105 | 0.355 | 0.153 |

### 8.3 GT 参考碰撞：obj_col（%）

四组该参考值完全相同：

| 范围 | 1 s | 2 s | 3 s | Average |
|---|---:|---:|---:|---:|
| GT ego trajectory | 1.332 | 1.256 | 1.199 | 1.262 |

### 8.4 结果解读与可比性限制

- Planning + Map + 0.5×Evo 相对 Zero-shot：Average L2 变化 -0.2986 m（降低 34.88%）；Average Collision 变化 -0.306 个百分点（相对降低 66.38%）。
- Planning + Map（Evo=0） 相对 Zero-shot：Average L2 变化 -0.2804 m（降低 32.76%）；Average Collision 变化 -0.342 个百分点（相对降低 74.19%）。
- 全部原生损失（Dynamic 关闭） 相对 Zero-shot：Average L2 变化 -0.2742 m（降低 32.03%）；Average Collision 变化 -0.308 个百分点（相对降低 66.81%）。

Planning + Map + 0.5×Evo 相比 Evo=0，Average L2 低 0.0182 m，三个时域 L2 均较低；但 Average Collision 高 0.036 个百分点，2 s 和 3 s 预测碰撞也较高。不能写成“Evo 在所有规划与安全指标上均提升”。
全损失相比 Planning + Map + 0.5×Evo 的 Average L2 高 0.0244 m，Average Collision 仅低 0.002 个百分点；相比 Evo=0，L2 和平均碰撞率均较高。现有单次结果不支持“加入全部监督损失必然获得最佳规划性能”。
这些相对百分比按表中已四舍五入的数值计算，并非统计显著性或置信区间。Evo=0 与主实验的直接模型配置差异已核查为单个权重；全损失另含新增监督范围、FP32 训练数值修复和中断恢复，所以不属于严格逐位单变量对照。
本报告 Snow 指标使用历史 Snow 原生推理分支，不是 Fog 后来统一 FP32 FPN 推理的复测值；如要跨 Snow/Fog 做严格数值对照，需要另行对齐推理精度协议。本次只整理 Snow 现存结果，不重测或混入 Fog 数据。

## 9. Entropy / Matching 与 Loss 变化记录

以下统计来自完成 JSON。S1/S2 为完整正式训练；S3 仅最后续训段。Evo=0 的匹配是保留前向的诊断统计，不代表 Evo 产生梯度。

| 项目 | Planning+Map+Evo | Evo=0 | 全损失最后续训段 |
|---|---:|---:|---:|
| 样本槽位（两卡合计） | 156,720 | 156,720 | 114,732 |
| Entropy 触发样本 | 156,720 | 156,720 | 114,732 |
| 选中 Agent 数 | 1,567,200 | 1,567,200 | 1,147,320 |
| 有效几何匹配数 | 648,866 | 229,260 | 368,968 |
| 触发但空匹配样本 | 20,802 | 65,725 | 10,027 |
| 空匹配 batch（rank 合计） | 0 | 1,072 | 0 |
| Matching coverage（匹配数/选中 Agent） | 41.40% | 14.63% | 32.16% |
| Empty-match rate（空匹配样本/触发样本） | 13.27% | 41.94% | 8.74% |

主实验三个 Loss 汇总量的首/末记录窗口均值：Planning 0.351843 → 0.192325；Map 3.766511 → 1.882036；加权 Evo 0.224627 → 0.197799。窗口各取前/后 100 个已记录点，不是逐步总体均值。Evo=0 的正式训练加权 Evo 全程为 0。全损失的六族训练变化以原始 audit_rank*.jsonl 为准，不用不同续训段拼接伪造完整趋势。

## 10. 最终 Checkpoint、配置和原始评测证据

### 10.1 Zero-shot

- Checkpoint：[iter_2930.pth](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/recoveries/stage2_amp_fp32_20261115/checkpoints/stage2/iter_2930.pth)。
- Checkpoint SHA256：`00af7b5403662a6b160cf04e608456d086f2647db9230925cf7284029caa4eeb`。
- 原始指标：[zero_shot_metrics.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/zero_shot_metrics.json)。
- 验证配置：[snow_boston_validation.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/configs/snow_boston_validation.py)；原始日志：[evaluation.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/zero_shot_20261118_113353/evaluation.log)。

### 10.2 Planning + Map + 0.5×Evo

- Checkpoint：[adaptation_final.pth](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/checkpoints/adaptation/adaptation_final.pth)。
- Checkpoint SHA256：`9ebc1816f18844ee8752835176d3db520ea2d62f0e3d70561ec6170f5bbed20c`。
- 原始指标：[oelad_metrics.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/oelad_metrics.json)。
- 完成记录：[adaptation_completed.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/reports/adaptation_completed.json)；配置：[snow_boston_oelad_batch12_20261119_074401_456567.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/profiles/batch12/configs/snow_boston_oelad_batch12_20261119_074401_456567.py)。
- 原始日志：[evaluation.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/oelad_20261119_142756/evaluation.log)。

### 10.3 Planning + Map（Evo=0）

- Checkpoint：[adaptation_final.pth](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/checkpoints/adaptation_final.pth)。
- Checkpoint SHA256：`7c5637bf9b9b4f5d39d92a993930fa04867ccfabdc2abe9d647bba01dd04b2bd`。
- 原始指标：[metrics_evo0.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/reports/metrics_evo0.json)。
- 完成记录：[completion.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/reports/completion.json)；配置：[train_evo0.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/configs/train_evo0.py)。
- 训练 / 评测日志：[train.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/logs/train.log) / [evaluation.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/logs/evaluation.log)。

### 10.4 全部原生损失（Dynamic 关闭）

- Checkpoint：[adaptation_final.pth](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/checkpoints/adaptation_final.pth)。
- Checkpoint SHA256：`9f98084b121f55391e5623577de7fe624ad58e1869a83aeb0ecf983dda8d2417`。
- 原始指标：[metrics_all_losses.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/metrics_all_losses.json)。
- 完成记录：[completion.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/reports/completion.json)；配置：[train_all_losses.py](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/configs/train_all_losses.py)。
- 训练 / 评测日志：[train.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/logs/train.log) / [evaluation.log](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/logs/evaluation.log)。

三组完整完成记录的关键字段（直接摘录）：

```json
{
  "Planning + Map + 0.5×Evo": {
    "completed": true,
    "iterations": 13060,
    "strict_load_passed": true,
    "optimizer_present": true,
    "all_model_optimizer_tensors_finite": true,
    "training_wall_seconds": 24016.921715259552
  },
  "Planning + Map（Evo=0）": {
    "completed": true,
    "iterations": 13060,
    "strict_load_passed": true,
    "optimizer_present": true,
    "all_model_optimizer_tensors_finite": true,
    "training_wall_seconds": 24043.932200193405
  },
  "全部原生损失（Dynamic 关闭）": {
    "completed": true,
    "iterations": 13060,
    "strict_load_passed": true,
    "optimizer_present": true,
    "all_model_optimizer_tensors_finite": true,
    "training_wall_seconds": 20530.908635139465
  }
}
```

## 11. 实际执行命令与环境

以下为历史实际命令记录；各组输出目录已存在，不应不加隔离地重新运行或覆盖。使用相应独立工程的 scripts/env.sh 设置正确 Python、PYTHONPATH 和 workspace 下的 TMPDIR。

**Zero-shot 评测**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/zero_shot_20261118_113353/command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad
source scripts/env.sh
bash tools/dist_test.sh configs/snow_boston_validation.py /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/recoveries/stage2_amp_fp32_20261115/checkpoints/stage2/iter_2930.pth 2 --seed 0 --deterministic --eval bbox --out /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/zero_shot_20261118_113353/predictions.pkl --tmpdir /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/tmp/eval_zero_shot_20261118_113353 --cfg-options work_dir=/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/zero_shot_20261118_113353
```

**主实验正式训练**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/logs/train_batch12_command_20261119_074656.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad
source scripts/env.sh
bash tools/dist_train.sh /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/profiles/batch12/configs/snow_boston_oelad_batch12_20261119_074401_456567.py 2 --seed 0 --deterministic --no-validate
```

**主实验评测**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/oelad_20261119_142756/command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad
source scripts/env.sh
bash tools/dist_test.sh configs/snow_boston_validation.py /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/checkpoints/adaptation/adaptation_final.pth 2 --seed 0 --deterministic --eval bbox --out /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/oelad_20261119_142756/predictions.pkl --tmpdir /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/tmp/eval_oelad_20261119_142756 --cfg-options work_dir=/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/work_dirs/evaluation/oelad_20261119_142756
```

**Evo=0 正式训练**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/logs/train_command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844
source scripts/env.sh
bash tools/dist_train.sh configs/train_evo0.py 2 --seed 0 --deterministic --no-validate
```

**Evo=0 评测**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/logs/evaluation_command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844
source scripts/env.sh
bash tools/dist_test.sh /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/configs/snow_boston_validation.py /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/checkpoints/adaptation_final.pth 2 --seed 0 --deterministic --eval bbox --out /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/work_dirs/evaluation/predictions.pkl --tmpdir /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/tmp/evaluation --cfg-options work_dir=/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/evo_weight0_20261119_145844/work_dirs/evaluation
```

**全损失最终续训**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/logs/train_command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800
source scripts/env.sh
bash tools/dist_train.sh configs/train_all_losses.py 2 --seed 0 --deterministic --no-validate
```

**全损失评测**（[命令原件](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/logs/evaluation_command.txt)）：

```bash
cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800
source scripts/env.sh
bash tools/dist_test.sh /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/configs/snow_boston_validation.py /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/checkpoints/adaptation_final.pth 2 --seed 0 --deterministic --eval bbox --out /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/work_dirs/evaluation/predictions.pkl --tmpdir /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/tmp/evaluation --cfg-options work_dir=/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/ablations/all_losses_no_dynamic_20261120_014210/recoveries/native_amp_audit_20261120_120800/work_dirs/evaluation
```

主要依赖来自实验环境快照：

| 软件 | 版本 |
|---|---|
| torch | 1.13.0+cu116 |
| torchvision | 0.14.0+cu116 |
| mmcv-full | 1.7.1 |
| mmdet | 2.28.2 |
| nuscenes-devkit | 1.1.10 |
| imagecorruptions | 1.1.2 |
| numpy | 1.23.5 |
| opencv-python | 4.8.1.78 |
| scipy | 1.10.1 |

Python：`/vepfs-mlp2/c20250505/240906016/jjy/Anaconda/envs/sparsedrive/bin/python`；环境证据：[environment.json](/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_snow_oelad/provenance/environment.json)。

## 12. 结果保存与报告核验

本报告只新增到 reviewer_case_study/additional-domain-shift-results。原有 Fog 报告、Snow 原始报告、训练代码、原始数据、图像、配置、日志及 Checkpoint 均不修改。整理时重新读取四份评测 JSON，核对四份实际 Checkpoint SHA256、Source/Target/Validation PKL 哈希以及各组原生规划评测代码哈希一致性；没有重新训练、评测、生成扰动或改 Split。
本报告既保留完整数值，也注明监督范围、精度、恢复状态与计数作用域。原始机器可读 JSON、配置和命令是后续核查的依据；本文件不替代或改写原始实验记录。
