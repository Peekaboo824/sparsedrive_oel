# CTRV-EKF V2 Posterior Loss 实现与验证

## 基线与范围

- 分支：`feat/ctrv-ekf-v1`；开始时 HEAD：`408e21935a1a57c440e68aa1a567266d2025f150`。
- 开始时工作树已有 E0/E1 远端超参对齐及未提交的训练/测试脚本。本轮以**当前工作树**为 V1 基线，未还原或覆盖这些改动。
- 修改前源码与 SHA256 保存在 `tests/ctrv_v2/baseline/`。E0/E1 配置、Detection/Motion Head、CTRV/EKF 数学及 Track Bank 的哈希保护均通过。
- `get_evo_loss()` 函数源码逐字符未改；原 Evo 的权重继续由当前配置的 `loss_weight=0.5` 管理，Dynamics 权重仍为 `lambda_dyn=0.1`。
- 本次没有训练完整 10 epoch，也没有评估新的模型性能。工程验证通过不代表性能提升。

## V2 流程

1. 当前帧正常前向及原有 Map/Planning Loss 保持不变。
2. 在调用 Evo 前，用原 Scene-local 历史流程运行当前模型的隔离感知，再递归滤波至 t。原 Entropy、Top-K、最高模态、轨迹解码、世界坐标转换与当前 Query→Track 关联保持不变。
3. 在独立滤波副本上预测 t+1，保留完整先验状态及协方差。预测、噪声、初始化、协方差门控与 V1 相同。
4. 临时给 `self.head` 注册只读 Forward Hook。原 `get_evo_loss()` 的 `copy.deepcopy(self.head)` 会带入同一个函数闭包；原隔离 Head 的一次 t+1 前向因此可被捕获。只保留末层 Detection 坐标和分类的 detached Tensor，不替换返回值。`finally` 语义的上下文退出保证移除 live Hook。
5. 原 Evo 按原逻辑完成伪标签匹配和 L1 损失。V2 不干预其返回值、梯度、伪标签或匹配。
6. 捕获的 t+1 检测按原 `PSEUDO_LABEL_THRESHOLD` 筛选机动车，用 **t+1 的 T_global** 转世界坐标。依据 EKF 预测位置、类别、Mahalanobis/距离门控进行 Hungarian 一对一关联；不使用 NN 未来预测位置做关联。
7. 匹配成功的滤波副本调用原 `CTRVEKF.update()`，以 `ekf.x[:2]` 作为位置后验目标。NN 世界坐标预测仍可微，观测和后验均停止梯度。损失仍是未加协方差权重的 L1。
8. 未匹配、低置信、时间不符、无有效下一帧或历史不足的目标跳过；全无效时返回连接 NN 计算图的零损失。

V2 使用的是 **t+1 实际到达后的延迟一致性监督**，不再将该目标称为仅依赖截至 t 历史的预测先验。实现不读取 t+2 数据。没有增加 t+1 感知推理，也没有额外改变原 Evo 已有的 live backbone BN 更新；原函数自身的既有行为仍保留。

## 修改文件

| 文件 | 本轮改动 |
| --- | --- |
| `projects/mmdet3d_plugin/models/sparsedrive.py` | 仅在 `forward_train()` 中分派 prior/posterior，准备历史、捕获原 Evo 的下一帧结果、完成后验损失 |
| `projects/mmdet3d_plugin/models/dynamics/dynamics_consistency.py` | 保留默认 Prior；新增 `prepare_posterior_dynamics()`，复用原历史/关联流程并暂存预测副本 |
| `projects/mmdet3d_plugin/models/dynamics/posterior.py` | 新增 `CaptureNextDetections`、`predict_track_copy()`、`next_observations()`、`PosteriorDynamicsLoss.finish()` |
| `projects/mmdet3d_plugin/models/dynamics/__init__.py` | 导出新接口 |
| `projects/configs/sparsedrive_small_stage2_ctrv_v2.py` | 继承 V1，只设置 `dynamics_target='posterior'` |
| `scripts/train_ctrv_e1.sh` | 仅允许通过 `CTRV_CONFIG` 选择配置；默认仍是 V1 |
| `scripts/train_ctrv_v2.sh` | 复用 E1 启动器，选择 V2 配置和独立输出目录 |
| `tests/ctrv_v2/test_posterior.py` | 13 项数学、关联、梯度、Hook 隔离、空目标及 V1/Evo 回归测试 |
| `tools/ctrv_v2/validate_fixed_replay.py` | 固定真实 NN 输出与真实历史模型观测，回放修改前后 V1、V2 和关闭分支 |
| `tests/ctrv_v1/test_ctrv_v1.py`、`test_v1_fixes.py` | 将遗留的配置断言 1.0/3407 同步为本轮开始前已采用的 0.5/0；不放宽数值回归容差 |

V2 没有修改 `ctrv_ekf.py`、`agent_track_bank.py`、两个原 Head 或 E0/E1 配置。关键增量 Diff 在 `tests/ctrv_v2/results/code_changes.patch`。

## 实际测试结果

| 检查 | 结果 | 日志/结果 |
| --- | --- | --- |
| 现有 V1 测试 | **41/41 通过**，含原数学、Entropy、因果历史、DDP 归约和启动器测试 | `tests/ctrv_v2/results/v1_tests.log` |
| 新 V2 测试 | **13/13 通过** | `tests/ctrv_v2/results/unit_tests.log` |
| Posterior 数学 | 与显式 Kalman Gain 修正一致；Joseph 协方差稳定；原 Track 与保存的 Prior 不被更新覆盖 | 新 V2 数学测试 |
| V1 Prior 固定真实输出回放 | 损失与输出梯度逐位相同，`rtol=atol=0` | `tests/ctrv_v2/results/fixed_replay.json` |
| 原 Evo 回放 | 数值、输出梯度、匹配位置、Top-K、模态逐位相同 | 同上 |
| 关闭/零权重 | Evo 权重 0/0.5/1.0 × disabled/lambda=0，共 6 组数值、梯度、选择、AdamW 输出参数更新/状态逐位相同 | 同上 |
| 源码/文件保护 | `get_evo_loss()` 源码完全相同；E0/E1、原 Head、CTRV/EKF 和 Track Bank 哈希相同 | `tests/ctrv_v2/results/protection.json` |
| 真实 FP32 Mini-batch | Forward/Backward 通过，Posterior 匹配 2 个目标；加权 `loss_dyn=0.017835999`，有效上游梯度非零 | `tests/ctrv_v2/results/real_v2/summary.json` |
| 真实 Optimizer 更新 | 同配置 Optimizer 连续 2 步完成；第二个样本 Dynamics 无匹配时安全返回零损失 | 同上 |
| 两卡 FP16 DDP | 实际 MMCV Runner/FP16 Optimizer Hook 完成 1 次更新，每 Rank 1 个真实样本；匹配数分别 1/2 | `tests/ctrv_v2/results/ddp_v2.log`、`ddp_summary.json` |

真实单样本中，**raw Posterior Loss** 的独立梯度范数：Backbone 26.422243、Neck 3.411573、Detection 17.564055、Motion 1.145341；加权后相应乘以 0.1。EKF 数值状态没有 autograd 图。

两卡 DDP 的全局 rank-mean 加权 Dynamics Loss 为 `0.0239158645`，两个 Rank 归约一致，所有记录损失与梯度有限，无 overflow/skip 报错。默认归一化仍是每 Rank 的有效 Agent 平均再经 DDP 平均，没有改成 Evo 的样本聚合。

固定回放还确认：V1 加权 Prior Loss `0.0626419112`，V2 加权 Posterior Loss `0.0223144535`。两者监督目标不同，这个大小差异**不是性能改善证据**。

### 回归测试的边界

- 精确回放固定 NN 输出、下一帧伪检测和历史模型观测，避免将独立 CUDA 前向的非确定性混入代码回归。没有扩大容差。
- 回放中的 Map/Planning 数值来自冻结 Golden，不等同重新运行完整真实 GT Loss 的精确回归。Head/配置哈希保护、新单元测试的实际图检查和真实训练 Smoke 是独立证据。
- 真实 CUDA Mini-batch 与 DDP 证明可运行和梯度存在，不宣称独立完整 CUDA 前向可逐位复现。
- Smoke 每卡 1 个样本；正式默认每卡 6 个样本的完整 V2 训练尚未执行。
- `posterior_candidate_count` 等额外调试信息在本地 `dynamics_diagnostics`/Rank JSON 中；原 Logger 继续归约最终 `matched_dyn_count`、active ratio、raw/weighted loss 等既有字段。

## 可执行命令

从仓库根目录执行：

```bash
CTRV_PY=/vepfs-mlp2/c20250505/240906016/jjy/Anaconda/envs/sparsedrive/bin/python
CTRV_REPEAT="$PWD/work_dirs/ctrv_v2_checks/$(date -u +%Y%m%d_%H%M%S_%N)"
mkdir -p "$CTRV_REPEAT"

PYTHONPATH=. OMP_NUM_THREADS=1 "$CTRV_PY" -m unittest discover \
  -s tests/ctrv_v1 -p 'test_*.py' -v
PYTHONPATH=. OMP_NUM_THREADS=1 "$CTRV_PY" -m unittest discover \
  -s tests/ctrv_v2 -p 'test_*.py' -v

# 使用新的输出路径，避免覆盖本次实际结果。
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. "$CTRV_PY" tools/ctrv_v1/validate_real_batch.py \
  --config projects/configs/sparsedrive_small_stage2_ctrv_v2.py \
  --mode enabled --output-dir "$CTRV_REPEAT/real" --steps 2 --gradient-conflict

CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=. OMP_NUM_THREADS=1 "$CTRV_PY" \
  -m torch.distributed.run --nproc_per_node=2 --master_port=29763 \
  tools/ctrv_v1/ddp_smoke.py \
  --config projects/configs/sparsedrive_small_stage2_ctrv_v2.py \
  --output-dir "$CTRV_REPEAT/ddp" --fp16

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. "$CTRV_PY" tools/ctrv_v2/validate_fixed_replay.py \
  --golden tests/ctrv_v2/results/before_v1/golden.pt \
  --output "$CTRV_REPEAT/replay.json"

# 查看 V2 正式训练命令，不启动训练、不创建输出文件。
bash scripts/train_ctrv_v2.sh --dry-run
# 启动独立的新训练，自动准备新 runtime infos 副本。
bash scripts/train_ctrv_v2.sh
```

V2 正式默认设置与 E1 相同：Singapore Stage2 初始化、Boston train 15,058 帧、总 Batch 12（两卡各 6）、LR 7.5e-5、seed 0、10 epoch/12,540 次更新，10 epoch 保存一次。E1 继续用 `bash scripts/train_ctrv_e1.sh`；省略 `dynamics_target` 即为 Prior。

## 限制与风险

- Posterior 依赖下一帧模型感知质量和关联正确性，仍可能受到教师漂移与错误关联影响，不保证优于 Prior。
- 没有固定教师缓存，也没有跨 Batch/Rank 持久 Track Bank；保持 Scene-local 历史窗口。
- EKF 观测只来自模型检测，未加入目标域 GT 框、ID、速度或未来轨迹。原有 Map/Planning/DN 和当前导航指令的 GT 使用协议保持原样，不能称为完全无目标域标注训练。
- 临时 Hook 针对当前 SparseDrive 的 Head deepcopy 接口，已验证真实单卡与两卡 DDP；没有验证其他 Head 实现或并发线程前向。
- `total_seconds` 是准备到结束的墙钟跨度，V2 的这个跨度包含共享 Evo 执行，不应直接视作新增模块的独占开销。
- 旧实验、Checkpoint、infos、缓存没有覆盖；本次验证仅写入新的 `tests/ctrv_v2/results/`。
