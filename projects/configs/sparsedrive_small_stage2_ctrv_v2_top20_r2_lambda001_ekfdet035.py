"""V2 EKF observation ablation: only history detection threshold 0.4 -> 0.35.

All training settings inherit the completed lambda_dyn=0.01 experiment.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001.py']

model = dict(evo_cfg=dict(ekf_detection_threshold=0.35))
