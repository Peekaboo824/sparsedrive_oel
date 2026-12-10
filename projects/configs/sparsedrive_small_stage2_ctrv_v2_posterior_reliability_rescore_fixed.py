"""Planning-only evaluation of the reliability variant with box offset correction."""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_posterior_reliability.py']

model = dict(head=dict(motion_plan_head=dict(
    planning_decoder=dict(correct_ego_box_offset=True))))
