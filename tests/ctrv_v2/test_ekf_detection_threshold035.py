"""Guard the single-variable EKF history-observation threshold experiment."""
import shlex
import subprocess
import unittest
from pathlib import Path

import numpy as np
import torch
from mmcv import Config

from projects.mmdet3d_plugin.models.dynamics.dynamics_consistency import observations


ROOT = Path(__file__).resolve().parents[2]
BASE = 'projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001.py'
VARIANT = 'projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py'


class EKFDetectionThreshold035Tests(unittest.TestCase):
    def test_training_config_diff_is_only_ekf_detection_threshold(self):
        base = Config.fromfile(str(ROOT / BASE))
        variant = Config.fromfile(str(ROOT / VARIANT))
        self.assertEqual(base.model.evo_cfg.ekf_detection_threshold, 0.4)
        self.assertEqual(variant.model.evo_cfg.ekf_detection_threshold, 0.35)
        self.assertEqual(variant.model.evo_cfg.lambda_dyn, 0.01)
        self.assertEqual(variant.model.evo_cfg.dynamics_top_k, 20)
        self.assertEqual(variant.model.evo_cfg.ekf_measurement_noise, [2.0, 2.0])
        variant.model.evo_cfg.ekf_detection_threshold = 0.4
        self.assertEqual(base._cfg_dict, variant._cfg_dict)

    def test_history_observation_filter_changes_only_expected_detection(self):
        scores = torch.tensor([0.34, 0.36])
        logits = torch.full((1, 2, 10), -20.0)
        logits[0, :, 0] = torch.logit(scores)
        boxes = torch.zeros(1, 2, 11)
        boxes[0, :, 0] = torch.tensor([1.0, 2.0])
        det = dict(classification=[logits], prediction=[boxes])
        meta = dict(T_global=np.eye(4))
        old_xy, _ = observations(det, meta, dict(ekf_detection_threshold=0.4))
        new_xy, labels = observations(det, meta, dict(ekf_detection_threshold=0.35))
        self.assertEqual(len(old_xy), 0)
        np.testing.assert_array_equal(new_xy, [[2.0, 0.0]])
        np.testing.assert_array_equal(labels, [0])

    def test_launcher_keeps_existing_budget_and_separate_output(self):
        command = ['bash', str(ROOT / 'scripts/train_ctrv_v2_top20_r2_lambda001_ekfdet035.sh'), '--dry-run']
        output = subprocess.check_output(command, cwd='/tmp', text=True)
        args = shlex.split(output.splitlines()[-1])
        self.assertIn(VARIANT, args)
        self.assertIn('model.evo_cfg.lambda_dyn=0.01', args)
        self.assertIn('model.evo_cfg.loss_weight=0.5', args)
        self.assertIn('runner.max_iters=12540', args)
        self.assertIn('optimizer.lr=7.5e-5', args)
        self.assertIn('total_batch_size=12', args)
        self.assertIn('--seed', args)
        self.assertEqual(args[args.index('--seed') + 1], '0')
        self.assertIn('ctrv_v2_top20_r2_lambda001_ekfdet035/', output)

    def test_fixed_rescore_eval_diff_is_only_decoder_flag(self):
        variant = Config.fromfile(str(ROOT / VARIANT))
        fixed = Config.fromfile(str(ROOT / VARIANT.replace('.py', '_rescore_fixed.py')))
        decoder = fixed.model.head.motion_plan_head.planning_decoder
        self.assertTrue(decoder.pop('correct_ego_box_offset'))
        self.assertEqual(variant._cfg_dict, fixed._cfg_dict)


if __name__ == '__main__':
    unittest.main()
