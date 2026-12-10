"""Inference ablation: corrected ego-box shift for the trained V2 lambda=.03 model.

Use with the same checkpoint as the original lambda=.03 evaluation. This changes
only planning collision rescoring; model weights and Dynamics Loss are unchanged.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda003.py']

model = dict(head=dict(motion_plan_head=dict(
    planning_decoder=dict(correct_ego_box_offset=True))))
