"""Planning evaluation for the EKF threshold 0.35 ablation with fixed box shift."""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py']

model = dict(head=dict(motion_plan_head=dict(
    planning_decoder=dict(correct_ego_box_offset=True))))
