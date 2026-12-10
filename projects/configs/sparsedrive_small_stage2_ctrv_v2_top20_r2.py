"""V2 ablation: Dynamics Top-K 20 and position measurement variance R=2 m².

The original Evo Top-K remains 10. R applies to historical EKF updates,
association, and the detached t+1 posterior update.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2.py']

model = dict(evo_cfg=dict(
    dynamics_top_k=20,
    ekf_measurement_noise=[2.0, 2.0],
))
