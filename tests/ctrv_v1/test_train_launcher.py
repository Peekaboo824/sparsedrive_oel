"""Exercise launcher temporary paths with real CPU tensor IPC, without training."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class LauncherTemporaryPathTests(unittest.TestCase):
    def test_remote_hyperparameters_survive_config_inheritance_and_launcher(self):
        from mmcv import Config, DictAction

        e0 = Config.fromfile(str(ROOT / 'projects/configs/sparsedrive_small_stage2_ctrv_e0.py'))
        e1 = Config.fromfile(str(ROOT / 'projects/configs/sparsedrive_small_stage2_ctrv_v1.py'))

        def assert_remote(cfg):
            self.assertEqual(cfg.model.evo_cfg.loss_weight, .5)
            self.assertEqual(cfg.total_batch_size, 12)
            self.assertEqual(cfg.optimizer.lr, 7.5e-5)
            self.assertEqual(cfg.optimizer.type, 'AdamW')
            self.assertEqual(cfg.optimizer.weight_decay, .001)
            self.assertEqual(cfg.optimizer.paramwise_cfg.custom_keys.img_backbone.lr_mult, .1)
            self.assertEqual(cfg.seed, 0)
            self.assertEqual(cfg.num_epochs, 10)
            self.assertEqual(cfg.num_iters_per_epoch, 1254)
            self.assertEqual(cfg.runner.max_iters, 12540)
            self.assertEqual(cfg.checkpoint_config.interval, 12540)
            self.assertEqual(cfg.evaluation.interval, 12540)
            self.assertEqual(cfg.lr_config.policy, 'CosineAnnealing')
            self.assertEqual(cfg.lr_config.warmup_iters, 500)
            self.assertEqual(cfg.lr_config.warmup_ratio, 1./3)
            self.assertEqual(cfg.lr_config.min_lr_ratio, .001)
            self.assertEqual(cfg.fp16.loss_scale, 32.)
            self.assertEqual(cfg.model.evo_cfg.ENTROPY_THRESHOLD, .2)
            self.assertEqual(cfg.model.evo_cfg.TOP_K_CAUSAL_AGENTS, 10)
            self.assertEqual(cfg.model.evo_cfg.PSEUDO_LABEL_THRESHOLD, .4)
            self.assertFalse(any(h['type'] == 'WindowLossStopHook' for h in cfg.custom_hooks))

        for cfg in (e0, e1):
            assert_remote(cfg)
        self.assertFalse(e0.model.evo_cfg.enable_dynamics_loss)
        self.assertTrue(e1.model.evo_cfg.enable_dynamics_loss)
        self.assertEqual(e1.model.evo_cfg.lambda_dyn, .1)
        for part in ('det_head', 'map_head', 'motion_plan_head'):
            self.assertEqual(e0.model.head[part], e1.model.head[part])
        self.assertEqual(e0.data.train.pipeline, e1.data.train.pipeline)

        for devices, local_batch in [('0,1', 6), ('0,1,2,3', 3)]:
            env = os.environ.copy()
            for key in ('SAMPLES_PER_GPU', 'MAX_ITERS', 'EPOCHS', 'SEED',
                        'VALIDATE', 'LOG_INTERVAL', 'WORKERS_PER_GPU'):
                env.pop(key, None)
            env['CUDA_VISIBLE_DEVICES'] = devices
            output = subprocess.check_output(
                ['bash', str(ROOT / 'scripts/train_ctrv_e1.sh'), '--dry-run'],
                cwd='/tmp', env=env, text=True)
            args = shlex.split(output.splitlines()[-1])
            options = args[args.index('--cfg-options')+1:]
            overrides = {k: DictAction._parse_iterable(v)
                         for k, v in (x.split('=', 1) for x in options)}
            merged = Config.fromfile(str(ROOT / args[args.index('tools/train.py')+1]))
            merged.merge_from_dict(overrides)
            assert_remote(merged)
            self.assertEqual(merged.data.samples_per_gpu, local_batch)
            self.assertEqual(merged.num_gpus, len(devices.split(',')))
            self.assertEqual(args[args.index('--seed')+1], '0')
            self.assertIn('--deterministic', args)

    def test_long_output_path_with_two_ranks_and_three_workers(self):
        with tempfile.TemporaryDirectory(prefix='ctrv_launcher_', dir=ROOT) as scratch:
            scratch = Path(scratch)
            work_dir = scratch / ('long_training_output_' + 'x' * 50)
            ann = scratch / 'existing_runtime.pkl'
            ann.touch()  # The CPU probe substitutes for training, so no PKL is read.
            probe = scratch / 'probe.py'
            probe.write_text('''import json
import multiprocessing.connection
import os
from pathlib import Path
import tempfile
import torch
from torch.utils.data import DataLoader, TensorDataset

tmp = tempfile.gettempdir()
with multiprocessing.connection.Listener() as listener:
    address = listener.address
    assert len(os.fsencode(address)) < 108
loader = DataLoader(TensorDataset(torch.arange(36).reshape(12, 3)),
                    batch_size=3, num_workers=3)
total = sum(int(batch[0].sum()) for batch in loader)
assert total == 630
result = dict(tmp=tmp, real_tmp=os.path.realpath(tmp), socket=address,
              workers=3, tensor_sum=total)
(Path(os.environ['LAUNCHER_PROBE_DIR']) /
 ('rank_' + os.environ['RANK'] + '.json')).write_text(json.dumps(result))
print('PASS: rank', os.environ['RANK'], 'socket bytes', len(os.fsencode(address)),
      'three-worker tensor IPC')
''')
            # Run the launcher's full shell path, replacing GPU training with two
            # actual torchrun CPU processes that transfer tensors from workers.
            shim = scratch / 'python_probe'
            shim.write_text('#!/usr/bin/env bash\nexec ' + shlex.join([
                sys.executable, '-m', 'torch.distributed.run', '--standalone',
                '--nproc_per_node=2', str(probe)]) + '\n')
            shim.chmod(0o755)
            env = os.environ.copy()
            env.update(CTRV_PYTHON=str(shim), WORK_DIR=str(work_dir),
                       TRAIN_ANN=str(ann), MAX_ITERS='1', VALIDATE='0',
                       CUDA_VISIBLE_DEVICES='0,1', OMP_NUM_THREADS='1',
                       LAUNCHER_PROBE_DIR=str(scratch))
            run = subprocess.run(['bash', str(ROOT / 'scripts/train_ctrv_e1.sh')],
                                 env=env, cwd='/tmp', text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout)
            for rank in range(2):
                result = json.loads((scratch / ('rank_%d.json' % rank)).read_text())
                self.assertEqual(result['real_tmp'], str(work_dir / 'tmp'))
                self.assertGreater(len(result['real_tmp']), 108)
                self.assertEqual(result['tensor_sum'], 630)
                # Only the short alias is cleaned; output/backing data remains.
                self.assertFalse(Path(result['tmp']).parent.exists())
            self.assertTrue((work_dir / 'tmp').is_dir())
            self.assertTrue((work_dir / 'console.log').is_file())
            print(run.stdout)


if __name__ == '__main__':
    unittest.main()
