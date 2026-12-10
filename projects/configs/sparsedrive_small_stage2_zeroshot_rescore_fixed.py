"""Singapore Stage2 -> Boston val, with the same corrected planning rescore as V2.

This evaluation config does not enable dynamics training or load Boston weights.
"""
_base_ = ['./sparsedrive_small_stage2.py']

model = dict(head=dict(motion_plan_head=dict(
    planning_decoder=dict(correct_ego_box_offset=True))))

eval_mode = dict(with_det=False, with_motion=False)
evaluation = dict(eval_mode=dict(with_det=False, with_motion=False))
