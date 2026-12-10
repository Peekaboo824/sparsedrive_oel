"""Focused checks for the Dynamics-only Top-K 20 and fixed R=2 ablation."""
import os
import shlex
import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch
from mmcv import Config, DictAction

from projects.mmdet3d_plugin.models.dynamics.agent_track_bank import associate
from projects.mmdet3d_plugin.models.dynamics.ctrv_ekf import CTRVEKF
from projects.mmdet3d_plugin.models.dynamics.dynamics_consistency import selected_predictions


ROOT = Path(__file__).resolve().parents[2]


class Top20R2Tests(unittest.TestCase):
    def test_dynamics_topk_expands_candidates_without_changing_default(self):
        boxes = torch.zeros(1, 25, 11)
        offsets = torch.zeros(1, 25, 6, 12, 2)
        offsets[0, :, 0, 0, 0] = torch.arange(25)
        outputs = (
            dict(prediction=[boxes]),
            {},
            dict(prediction=[offsets], classification=[torch.zeros(1, 25, 6)]),
            {},
            dict(attn_weights_gnn=torch.arange(26.).reshape(1, 1, 26),
                 topk_indices_det=torch.arange(25).reshape(1, 25)),
        )
        old_indices, old_modes, old_positions = selected_predictions(
            outputs, 0, {'TOP_K_CAUSAL_AGENTS': 10})
        indices, modes, positions = selected_predictions(
            outputs, 0, {'TOP_K_CAUSAL_AGENTS': 10, 'dynamics_top_k': 20})
        self.assertEqual(len(indices), 20)
        self.assertEqual(len(old_indices), 10)
        torch.testing.assert_close(indices[:10], old_indices)
        torch.testing.assert_close(modes[:10], old_modes)
        torch.testing.assert_close(positions[:10], old_positions)

    def test_larger_r_moves_fixed_posterior_toward_prior(self):
        old = CTRVEKF(measurement_noise=[.5, .5]).initialize([0., 0.], 2., 0., 0.)
        new = CTRVEKF(measurement_noise=[2., 2.]).initialize([0., 0.], 2., 0., 0.)
        np.testing.assert_array_equal(old.predict(.5), new.predict(.5))
        prior = old.get_prior_position()
        z = np.array([3., 2.])
        old.update(z)
        new.update(z)
        self.assertLess(np.linalg.norm(new.x[:2]-prior), np.linalg.norm(old.x[:2]-prior))
        self.assertGreater(np.trace(new.P[:2, :2]), np.trace(old.P[:2, :2]))
        np.testing.assert_array_equal(new.get_prior_position(), prior)

    def test_r_also_changes_mahalanobis_gate_but_not_distance_gate(self):
        old = dict(ekf=CTRVEKF(measurement_noise=[.5, .5]).initialize([0., 0.]), label=0)
        new = dict(ekf=CTRVEKF(measurement_noise=[2., 2.]).initialize([0., 0.]), label=0)
        self.assertEqual(associate(np.array([[4., 0.]]), np.array([0]), [old]), [])
        self.assertEqual(associate(np.array([[4., 0.]]), np.array([0]), [new]), [(0, 0)])
        self.assertEqual(associate(np.array([[7., 0.]]), np.array([0]), [new]), [])

    def test_variant_changes_only_dynamics_topk_and_r(self):
        base = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v2.py'))
        variant = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2.py'))
        self.assertEqual(base.model.evo_cfg.TOP_K_CAUSAL_AGENTS, 10)
        self.assertEqual(variant.model.evo_cfg.TOP_K_CAUSAL_AGENTS, 10)
        self.assertEqual(variant.model.evo_cfg.dynamics_top_k, 20)
        self.assertEqual(variant.model.evo_cfg.ekf_measurement_noise, [2., 2.])
        variant.model.evo_cfg.pop('dynamics_top_k')
        variant.model.evo_cfg.ekf_measurement_noise = [.5, .5]
        self.assertEqual(base._cfg_dict, variant._cfg_dict)

    def test_launcher_uses_variant_without_overwriting_r_or_topk(self):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '0,1'
        output = subprocess.check_output(
            ['bash', str(ROOT/'scripts/train_ctrv_v2_top20_r2.sh'), '--dry-run'],
            cwd='/tmp', env=env, text=True)
        args = shlex.split(output.splitlines()[-1])
        cfg = Config.fromfile(str(ROOT/args[args.index('tools/train.py')+1]))
        cfg.merge_from_dict({key: DictAction._parse_iterable(value)
            for key, value in (x.split('=', 1) for x in args[args.index('--cfg-options')+1:])})
        self.assertEqual(cfg.model.evo_cfg.TOP_K_CAUSAL_AGENTS, 10)
        self.assertEqual(cfg.model.evo_cfg.dynamics_top_k, 20)
        self.assertEqual(cfg.model.evo_cfg.ekf_measurement_noise, [2., 2.])
        self.assertEqual(cfg.model.evo_cfg.dynamics_target, 'posterior')
        self.assertEqual(cfg.model.evo_cfg.lambda_dyn, .1)
        self.assertEqual(cfg.runner.max_iters, 12540)
        self.assertEqual(cfg.total_batch_size, 12)


if __name__ == '__main__':
    unittest.main()
