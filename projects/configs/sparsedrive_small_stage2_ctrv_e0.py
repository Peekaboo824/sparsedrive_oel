"""E0: training hyperparameters from the supplied remote Evo-only run.

The old configuration remains untouched. Both E0/E1 use Evo weight .5, total
batch 12, LR 7.5e-5, seed 0 and a complete 10-epoch cosine schedule. The local
default is 2 GPUs x 6; the remote run used 4 GPUs x 3 (different local BN batch).
The E1 launcher also supports 4 visible GPUs to recover the remote batch layout.
"""
_base_ = ['./sparsedrive_small_stage2.py']
model = dict(evo_cfg=dict(loss_weight=0.5, enable_dynamics_loss=False))

total_batch_size = 12
num_gpus = 2
batch_size = total_batch_size // num_gpus
# The supplied baseline's Boston train split has 15,058 frames. Keep its floor
# division and iteration budget: 1,254 updates/epoch, 12,540 updates in total.
num_iters_per_epoch = 15058 // total_batch_size
num_epochs = 10
checkpoint_epoch_interval = 10
data = dict(samples_per_gpu=batch_size, workers_per_gpu=3)
optimizer = dict(lr=7.5e-5)
runner = dict(max_iters=num_iters_per_epoch * num_epochs)
checkpoint_config = dict(interval=num_iters_per_epoch * checkpoint_epoch_interval)
evaluation = dict(interval=num_iters_per_epoch * num_epochs)

# Remove only the audited early-stop hook; retain unrelated parent hooks.
from mmcv import Config as _Config
custom_hooks = [hook for hook in _Config.fromfile(
    '{{fileDirname}}/sparsedrive_small_stage2.py').get('custom_hooks', [])
    if hook['type'] != 'WindowLossStopHook']
del _Config
custom_hooks.append(dict(type='DynamicsDiagnosticsHook', priority='NORMAL'))
custom_imports = dict(
    imports=['projects.mmdet3d_plugin.models.dynamics.diagnostics'],
    allow_failed_imports=False)
# Both comparison runs must pass --seed 0 --deterministic to tools/train.py;
# that existing entrypoint overwrites cfg.seed with its CLI seed (default 0).
seed = 0
