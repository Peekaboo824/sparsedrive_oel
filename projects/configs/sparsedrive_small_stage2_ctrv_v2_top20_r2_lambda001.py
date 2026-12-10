"""V2 Top-20/R=2 ablation with only lambda_dyn reduced to 0.01."""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2.py']

model = dict(evo_cfg=dict(lambda_dyn=0.01))
