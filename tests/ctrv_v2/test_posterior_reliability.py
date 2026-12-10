"""Independent checks for the opt-in NIS gate and posterior covariance weight."""
import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config, DictAction

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tests/ctrv_v1'))
sys.path.insert(0, str(ROOT/'tests/ctrv_v2'))
from test_ctrv_v1 import synthetic_outputs
from test_posterior import model_for, history_data, stationary
from projects.mmdet3d_plugin.models.sparsedrive import SparseDrive
from projects.mmdet3d_plugin.models.dynamics.ctrv_ekf import CTRVEKF
from projects.mmdet3d_plugin.models.dynamics.posterior_reliability import (
    ReliablePosteriorDynamicsLoss, normalized_innovation_squared,
    posterior_covariance_weight, reliability_weighted_l1, reliability_metrics)

PREFIX = 'projects.mmdet3d_plugin.models.dynamics.'


def pending(observation, threshold=5.99):
    prediction = torch.tensor([[1., 1.]], requires_grad=True)
    ekf = CTRVEKF(process_noise=[.01]*5, measurement_noise=[2., 2.],
                  initial_covariance=[.1]*5).initialize([0., 0.])
    ekf.predict(.5)
    model = types.SimpleNamespace(evo_cfg=dict(
        dynamics_reliability_nis_threshold=threshold,
        dynamics_covariance_reference_variance=2.,
        ekf_association_gate=9.21, ekf_max_association_distance=6.))
    sample = dict(timestamp=1.5, candidates=[dict(
        ekf=ekf, label=0, prediction=prediction[0], observation_count=3, age=0.)])
    objective = ReliablePosteriorDynamicsLoss(model, prediction.sum()*0.,
        {0:sample}, dict(ekf_seconds=0., unavailable_dyn_target_count=0,
                         batch_size=1), time.perf_counter())
    z = torch.tensor(observation, dtype=torch.float32).reshape(1, 1, 2).requires_grad_()
    box = torch.cat((z, torch.zeros(1, 1, 9)), -1)
    cls = torch.full((1, 1, 10), -8., requires_grad=True)
    with torch.no_grad(): cls[0, 0, 0] = 8.
    detections = dict(prediction=[box], classification=[cls])
    data = dict(next_img_metas=[dict(timestamp=1.5, T_global=np.eye(4))])
    return objective, detections, data, prediction, z, cls


class ReliabilityMathTests(unittest.TestCase):
    def test_nis_uses_prior_before_update(self):
        objective, *_ = pending([.5, -.2])
        ekf = objective.samples[0]['candidates'][0]['ekf']
        before = copy.deepcopy(ekf)
        z = np.array([.5, -.2])
        residual = z - before.x[:2]
        expected = residual @ np.linalg.solve(before.P[:2, :2] + before.R, residual)
        self.assertAlmostEqual(normalized_innovation_squared(ekf, z), expected)
        np.testing.assert_array_equal(ekf.x, before.x)
        np.testing.assert_array_equal(ekf.P, before.P)
        ekf.update(z)
        self.assertLess(np.trace(ekf.P[:2, :2]), np.trace(before.P[:2, :2]))
        self.assertGreater(posterior_covariance_weight(ekf, 2.)[0], 0.)

    def test_weight_decreases_with_uncertainty_and_rejects_invalid_parameters(self):
        ekf = CTRVEKF().initialize([0., 0.])
        ekf.P[:2, :2] = np.eye(2) * .5
        high_confidence, _ = posterior_covariance_weight(ekf, 2.)
        ekf.P[:2, :2] = np.eye(2) * 8.
        low_confidence, variance = posterior_covariance_weight(ekf, 2.)
        self.assertGreater(high_confidence, low_confidence)
        self.assertEqual(variance, 8.)
        with self.assertRaises(ValueError): posterior_covariance_weight(ekf, 0.)

    def test_weighted_l1_detaches_target_and_weight_and_preserves_v2_at_unit_weights(self):
        prediction = torch.tensor([[2., -1.], [4., 3.]], requires_grad=True)
        target = torch.tensor([[0., 0.], [1., 0.]], requires_grad=True)
        weights = torch.tensor([.25, 1.], requires_grad=True)
        value = reliability_weighted_l1(prediction, target, weights)
        expected = ((prediction.detach()-target.detach()).abs().mean(-1)
                    * weights.detach()).mean()
        torch.testing.assert_close(value.detach(), expected)
        value.backward()
        self.assertGreater(float(prediction.grad.abs().sum()), 0.)
        self.assertIsNone(target.grad)
        self.assertIsNone(weights.grad)
        torch.testing.assert_close(reliability_weighted_l1(
            prediction, target, torch.ones(2)), F.l1_loss(prediction, target))
        empty = prediction[:0]
        zero = reliability_weighted_l1(empty, target[:0], weights[:0])
        self.assertEqual(float(zero), 0.)
        self.assertTrue(zero.requires_grad)

    def test_fp16_predictions_keep_finite_gradient(self):
        prediction = torch.tensor([[2., -1.]], dtype=torch.float16, requires_grad=True)
        target = torch.tensor([[0., 0.]], dtype=torch.float32, requires_grad=True)
        weight = torch.tensor([.5], dtype=torch.float32, requires_grad=True)
        loss = reliability_weighted_l1(prediction, target, weight)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))
        self.assertIsNone(target.grad)
        self.assertIsNone(weight.grad)

    def test_gate_skips_outlier_but_keeps_original_association_unchanged(self):
        objective, det, data, prediction, z, cls = pending([.1, 0.])
        prior = copy.deepcopy(objective.samples[0]['candidates'][0]['ekf'])
        loss = objective.finish(det, data)
        stats = objective.stats
        self.assertEqual(stats['posterior_association_count'], 1)
        self.assertEqual(stats['matched_dyn_count'], 1)
        self.assertEqual(stats['nis_rejection_count'], 0)
        target = torch.as_tensor(objective.samples[0]['candidates'][0]['ekf'].x[:2], dtype=torch.float32)
        weight, _ = posterior_covariance_weight(objective.samples[0]['candidates'][0]['ekf'], 2.)
        torch.testing.assert_close(loss.detach(), (prediction[0].detach()-target).abs().mean() * weight)
        self.assertLess(normalized_innovation_squared(prior, [.1, 0.]), 5.99)
        loss.backward()
        self.assertGreater(float(prediction.grad.abs().sum()), 0.)
        self.assertIsNone(z.grad)
        self.assertIsNone(cls.grad)

        objective, det, data, prediction, z, cls = pending([0., 0.])
        prior = objective.samples[0]['candidates'][0]['ekf']
        sigma = prior.P[0, 0] + prior.R[0, 0]
        outlier = float(np.sqrt(7. * sigma))
        with torch.no_grad(): det['prediction'][0][0, 0, 0] = outlier
        self.assertGreater(normalized_innovation_squared(prior, [outlier, 0.]), 5.99)
        self.assertLess(normalized_innovation_squared(prior, [outlier, 0.]), 9.21)
        loss = objective.finish(det, data)
        self.assertEqual(objective.stats['posterior_association_count'], 1)
        self.assertEqual(objective.stats['nis_rejection_count'], 1)
        self.assertEqual(objective.stats['matched_dyn_count'], 0)
        self.assertEqual(float(loss), 0.)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
        self.assertIsNone(z.grad)
        self.assertIsNone(cls.grad)

    def test_missing_detection_and_zero_metrics_are_safe(self):
        objective, _, data, prediction, *_ = pending([.1, 0.])
        loss = objective.finish(None, data)
        self.assertEqual(float(loss), 0.)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
        metrics = reliability_metrics(objective.stats, torch.device('cpu'))
        self.assertEqual(metrics['dyn_rel_nis_rejection_rate'], 0.)
        self.assertEqual(metrics['dyn_rel_weight_mean'], 0.)


class ReliabilityIntegrationTests(unittest.TestCase):
    def test_evo_and_existing_losses_are_exactly_unchanged(self):
        results = []
        for mode in ('posterior', 'posterior_reliability'):
            outputs, data = synthetic_outputs(), history_data()
            model = model_for(outputs, mode)
            model.evo_cfg.update(dynamics_reliability_nis_threshold=5.99,
                                 dynamics_covariance_reference_variance=2.)
            with patch(PREFIX+'dynamics_consistency.HistoricalPerception') as teacher:
                teacher.return_value.side_effect = stationary
                losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **data)
            grads = torch.autograd.grad(losses['loss_evo'],
                [outputs[0]['prediction'][-1], outputs[2]['prediction'][-1]], retain_graph=True)
            results.append((losses['loss_evo'], losses['map_loss'], losses['planning_loss'], *grads))
            self.assertEqual(model.head.calls, 1)
            self.assertEqual(len(model.head._forward_hooks), 0)
            self.assertGreater(model.dynamics_diagnostics['matched_dyn_count'], 0)
            dyn_grads = torch.autograd.grad(losses['loss_dyn'],
                [outputs[0]['prediction'][-1], outputs[2]['prediction'][-1]])
            self.assertTrue(all(float(g.abs().sum()) > 0 for g in dyn_grads))
        for old, new in zip(*results):
            torch.testing.assert_close(old, new, rtol=0, atol=0)

    def test_disabled_and_zero_weight_skip_new_branch(self):
        for flags in (dict(enable_dynamics_loss=False), dict(lambda_dyn=0.)):
            outputs, data = synthetic_outputs(), history_data()
            model = model_for(outputs, 'posterior_reliability')
            model.evo_cfg.update(flags)
            with patch(PREFIX+'posterior_reliability.prepare_reliable_posterior_dynamics',
                       side_effect=AssertionError('must skip')):
                losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **data)
            self.assertNotIn('loss_dyn', losses)

    def test_config_and_launcher_preserve_baseline_except_reliability(self):
        base = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v2_top20_r2_lambda001_ekfdet035.py'))
        variant = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v2_posterior_reliability.py'))
        self.assertEqual(variant.model.evo_cfg.dynamics_target, 'posterior_reliability')
        self.assertEqual(variant.model.evo_cfg.loss_weight, .5)
        self.assertEqual(variant.model.evo_cfg.lambda_dyn, .01)
        self.assertEqual(variant.runner.max_iters, 12540)
        self.assertEqual(variant.model.evo_cfg.ekf_detection_threshold, .35)
        self.assertEqual(len(variant.custom_hooks), len(base.custom_hooks)+1)
        variant.model.evo_cfg.dynamics_target = 'posterior'
        variant.model.evo_cfg.pop('dynamics_reliability_nis_threshold')
        variant.model.evo_cfg.pop('dynamics_covariance_reference_variance')
        variant.custom_hooks.pop()
        variant.custom_imports = base.custom_imports
        self.assertEqual(base._cfg_dict, variant._cfg_dict)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '0,1'
        output = subprocess.check_output(['bash', str(ROOT/'scripts/train_ctrv_v2_posterior_reliability.sh'),
                                          '--dry-run'], env=env, cwd='/tmp', text=True)
        args = shlex.split(output.splitlines()[-1])
        self.assertIn('sparsedrive_small_stage2_ctrv_v2_posterior_reliability.py',
                      args[args.index('tools/train.py')+1])
        self.assertIn('ctrv_v2_posterior_reliability', args[args.index('--work-dir')+1])
        self.assertEqual(args[args.index('--seed')+1], '0')
        self.assertIn('runner.max_iters=12540', args)


if __name__ == '__main__':
    unittest.main()
