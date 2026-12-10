"""V2: identical V1 experiment, with detached t+1 EKF posterior L1 targets.

This is a delayed consistency target after the t+1 image arrives, not a causal
t+1 prediction prior. No measurements beyond the paired next frame are used.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v1.py']
model = dict(evo_cfg=dict(dynamics_target='posterior'))

# Evaluation only: planning L2 and collision rates are the reported metrics.
# Keep model.task_config unchanged: planning still uses detection/motion outputs.
eval_mode = dict(with_det=False, with_motion=False)
evaluation = dict(eval_mode=dict(with_det=False, with_motion=False))
