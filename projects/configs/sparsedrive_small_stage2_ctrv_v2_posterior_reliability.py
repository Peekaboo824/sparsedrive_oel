"""Independent V2 ablation: NIS-filtered, covariance-weighted posterior L1.

Everything else inherits the completed Top-20/R=2/lambda=0.01/history=0.35 run.
The original posterior objective and every existing experiment config stay intact.
"""
_base_ = ['./sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py']

model = dict(evo_cfg=dict(
    dynamics_target='posterior_reliability',
    dynamics_reliability_nis_threshold=5.99,  # 2D chi-square 95% reference
    dynamics_covariance_reference_variance=2.0,  # m^2; initial ablation value
))

# Preserve all parent hooks; add detached diagnostics only for this variant.
from mmcv import Config as _Config
_parent = _Config.fromfile(
    '{{fileDirname}}/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py')
custom_hooks = [dict(hook) for hook in _parent.custom_hooks]
custom_hooks.append(dict(type='CTRVPosteriorReliabilityDiagnosticsHook', priority='NORMAL'))
custom_imports = dict(
    imports=['projects.mmdet3d_plugin.models.dynamics.diagnostics',
             'projects.mmdet3d_plugin.models.dynamics.posterior_reliability'],
    allow_failed_imports=False)
del _Config, _parent
