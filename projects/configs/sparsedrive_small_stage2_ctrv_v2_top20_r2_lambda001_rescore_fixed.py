"""Inference ablation: corrected ego-box shift for the trained V2 lambda=.01 model.

Use with the original lambda=.01 checkpoint for a paired decoder comparison.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001.py']

model = dict(head=dict(motion_plan_head=dict(
    planning_decoder=dict(correct_ego_box_offset=True))))
