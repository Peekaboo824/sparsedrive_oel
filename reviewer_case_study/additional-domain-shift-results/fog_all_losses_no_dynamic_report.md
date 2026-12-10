# Boston Fog severity2: all native losses, Dynamic disabled

Root: `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_fog_oelad/ablations/all_losses_no_dynamic_20261122_130500`
Stage: complete; UTC: 2026-11-22T20:15:38.223247+00:00

Enabled6families/43scalars:24Detection(cls/box/centerness/yawness),12Map,2AgentMotionPrediction,3Planning,1DenseDepth and1Evo. Native weights retained: Detectioncls2/box0.25/cns+yaw1; Mapcls1/line10; Predictioncls+reg0.2; Planningcls0.5/reg1/status1; Depth0.2; Evo0.5. No group reweighting. Dynamic disabled in config and asserted absent from actual backward loss dictionary.
This adds target detection/agent-trajectory/LiDAR-depth GT supervision explicitly requested by the user. It is not an unsupervised or Planning+Map+Evo-only experiment. Evo pseudo targets remain predicted next-frame boxes under the native entropy0.2/Top10/confidence0.4/nearest-neighbor2m logic. Native state/BN/RNG behavior retained.
Only three loss aggregation statements were restored relative to the common-precision baseline; model structure/config and all optimizer/schedule settings unchanged. Initialization is the same Clean Source Stage2 model, not any adapted checkpoint; new AdamW optimizer and scheduler. Model parameters trainable range unchanged.
Same2GPUs xbatch6/global12, LR5.625e-5, wd0.001, backboneLRx0.1, clip25,500warmup/Cosine, FP16scale32, seed0,20nominalepochs/max13060 and native early-stop1600/3200/0.0007. FPN and MapcostFP32; FPN alsoFP32at inference to match the three prior re-evaluated references. Model math/weights remain unchanged by precision and I/O safeguards.
Source350/14078, Boston target195/7840 and Bostonval77/3090; same Fogseverity2 images and annotation hashes, all scene intersections0. Current and next six cameras useFog paths only. No validation used during training.
8GiB persistent actual-data storage reservation, root-scoped borrowing/replenishment and atomic checkpoint writes retained. Every500steps keep2 plus nativefinal-save and full final model+AdamW; extra stability checkpoint250 matches priorFog profile.
Native AMP is unchanged. Passive counters verify optimizer.step is skipped for nonfinite gradients and that model/buffers/AdamW remain finite; safe AMP skips are recorded, not treated as fatal. Six families must be present every iteration, all43sum to total; Dynamic never participates. Raw structural forward nonfinite errors still fail and save diagnostic inputs/batch.
Gradient check passed: True; training completed: True. Final model: `checkpoints/adaptation_final.pth`.

Run: `bash /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_fog_oelad/ablations/all_losses_no_dynamic_20261122_130500/scripts/run_all.sh`

| Model | Metric | 1s | 2s | 3s | Average |
|---|---|---:|---:|---:|---:|
| Zero-shot | obj_col (percent) | 1.332 | 1.256 | 1.199 | 1.262 |
| Zero-shot | obj_box_col (percent) | 0.038 | 0.076 | 0.476 | 0.197 |
| Zero-shot | L2 (m) | 0.3634 | 0.6961 | 1.1256 | 0.7284 |
| Planning+Map+0.5Evo | obj_col (percent) | 1.332 | 1.256 | 1.199 | 1.262 |
| Planning+Map+0.5Evo | obj_box_col (percent) | 0.038 | 0.057 | 0.279 | 0.125 |
| Planning+Map+0.5Evo | L2 (m) | 0.2857 | 0.5498 | 0.8996 | 0.5784 |
| Planning+Map; Evo0 | obj_col (percent) | 1.332 | 1.256 | 1.199 | 1.262 |
| Planning+Map; Evo0 | obj_box_col (percent) | 0.0 | 0.01 | 0.323 | 0.111 |
| Planning+Map; Evo0 | L2 (m) | 0.2832 | 0.5466 | 0.9027 | 0.5775 |
| All losses exceptDynamic | obj_col (percent) | 1.332 | 1.256 | 1.199 | 1.262 |
| All losses exceptDynamic | obj_box_col (percent) | 0.019 | 0.086 | 0.381 | 0.162 |
| All losses exceptDynamic | L2 (m) | 0.2992 | 0.5671 | 0.9184 | 0.5949 |

obj_box_col is model-predicted collision excludingGT collisions; obj_col isGT collision. Same native metric code and horizon aggregation for all models.

```json
{
  "completed": true,
  "checkpoint": "/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_fog_oelad/ablations/all_losses_no_dynamic_20261122_130500/checkpoints/adaptation_final.pth",
  "checkpoint_sha256": "d1d8fc4acd042141854a8879e1fea24f69cc232319e30c695bdcb4d616a7d1fa",
  "iterations": 13060,
  "planned_max_iterations": 13060,
  "native_early_stop": false,
  "strict_load_passed": true,
  "optimizer_present": true,
  "all_model_optimizer_tensors_finite": true,
  "all_six_loss_families_every_step": true,
  "dynamic_loss_absent_every_step": true,
  "evo_weight": 0.5,
  "native_amp_skipped_global_iterations": 5,
  "successful_optimizer_updates": 13055,
  "training_wall_seconds": 24956.38502573967,
  "totals": {
    "samples": 156720,
    "triggered": 156720,
    "selected_agents": 1567200,
    "valid_matches": 523723,
    "triggered_empty": 10356,
    "empty_batches": 0,
    "batches": 26120,
    "nonfinite_gradient_steps": 10,
    "native_amp_skipped_updates": 10,
    "optimizer_updates": 26110
  },
  "matching_coverage": 0.33417751403777435,
  "empty_match_rate": 0.06607963246554364,
  "initialization": "/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_visual_domain_shift/recoveries/stage2_amp_fp32_20261115/checkpoints/stage2/iter_2930.pth",
  "resumed_from": null,
  "resumed_optimizer": false,
  "start_iteration": 0,
  "fresh_optimizer_verified": true,
  "target_annotation_sha256": "24784e6e7f5cdc9d852151bb4f0e05175f0ed44e6eb8b5ad9737af41fe6c1872",
  "config": "/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_fog_oelad/ablations/all_losses_no_dynamic_20261122_130500/configs/train_all_losses.py"
}
```
