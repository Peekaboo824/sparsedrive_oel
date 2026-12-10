import ast
import copy
import importlib
import json
from pathlib import Path
import sys
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tests/ctrv_v1'))
from test_ctrv_v1 import synthetic_outputs, input_data, harness
from projects.mmdet3d_plugin.models.sparsedrive import SparseDrive
from projects.mmdet3d_plugin.models.dynamics.ctrv_ekf import CTRVEKF
from projects.mmdet3d_plugin.models.dynamics.agent_track_bank import AgentTrackBank
from projects.mmdet3d_plugin.models.dynamics.dynamics_consistency import (
    dynamics_loss, prepare_posterior_dynamics, compute_dynamics_loss)
from projects.mmdet3d_plugin.models.dynamics.posterior import (
    CaptureNextDetections, PosteriorDynamicsLoss, predict_track_copy)

PREFIX = 'projects.mmdet3d_plugin.models.dynamics.'
BASE = ROOT/'tests/ctrv_v2/baseline'


def history_data():
    data = input_data()
    data['next_img_metas'] = [dict(m, timestamp=1.5) for m in data['next_img_metas']]
    data['dynamics_context'] = [dict(scene_token=str(b), has_valid_next_frame=True,
        current_timestamp=1., next_timestamp=1.5,
        history=[dict(scene_token=str(b), img_metas=dict(timestamp=i*.5)) for i in range(3)])
        for b in range(2)]
    return data


def stationary(frames, cfg):
    return [(i*.5, np.array([[0., 0.]]), np.array([0])) for i in range(3)]


class Head(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.current = outputs
        nxt = synthetic_outputs()
        nxt[0]['prediction'][-1] = torch.full_like(nxt[0]['prediction'][-1], .3, requires_grad=True)
        self.next = nxt
        self.bn = nn.BatchNorm1d(2)
        self.calls = 0

    def forward(self, features, data):
        self.calls += 1
        self.bn(torch.ones(2, 2))
        return self.current if self.training else self.next

    def loss(self, outputs, data):
        return dict(map_loss=outputs[0]['prediction'][-1].square().mean(),
                    planning_loss=outputs[2]['prediction'][-1].square().mean())


def model_for(outputs, target):
    model = harness(outputs)
    model.evo_cfg.update(enable_dynamics_loss=True, lambda_dyn=.1,
                         loss_weight=.5, dynamics_target=target)
    model.head = Head(outputs)
    model.feature_calls = 0
    def extract(*args, **kwargs):
        model.feature_calls += 1
        return ([], None) if len(args) > 1 else []
    model.extract_feat = extract
    model.get_evo_loss = types.MethodType(SparseDrive.get_evo_loss, model)
    return model


def baseline_module():
    mod = types.ModuleType('pre_v2_dynamics')
    mod.__package__ = PREFIX.rstrip('.')
    exec(compile((BASE/'dynamics_consistency.py.txt').read_text(), 'pre_v2', 'exec'), mod.__dict__)
    return mod


class PosteriorMathTests(unittest.TestCase):
    def test_measurement_posterior_matches_closed_form_and_retains_prior(self):
        bank = AgentTrackBank({})
        bank.time = 1.
        track = dict(ekf=CTRVEKF().initialize([0., 0.], 2., .3, .1), label=0)
        before = copy.deepcopy(track)
        candidate = predict_track_copy(bank, track, 1.5)
        ekf = candidate['ekf']
        x, p = ekf.x.copy(), ekf.P.copy()
        prior = ekf.get_prior_position()
        z = prior + [.4, -.2]
        gain = p[:, :2] @ np.linalg.inv(p[:2, :2]+ekf.R)
        expected = x + gain @ (z-x[:2])
        ekf.update(z)
        np.testing.assert_allclose(ekf.x, expected, atol=1e-14)
        np.testing.assert_array_equal(ekf.get_prior_position(), prior)
        np.testing.assert_array_equal(track['ekf'].x, before['ekf'].x)
        np.testing.assert_array_equal(track['ekf'].P, before['ekf'].P)
        self.assertLess(np.linalg.norm(ekf.x[:2]-z), np.linalg.norm(prior-z))
        self.assertGreater(np.linalg.eigvalsh(ekf.P).min(), 0.)
        np.testing.assert_array_equal(prior, bank.predict_prior(track, 1.5))

    def pending(self, future, predictions=None, labels=None):
        if predictions is None:
            predictions = torch.tensor([[1., 1.], [9., 1.]], requires_grad=True)
        candidates = []
        for i, xy in enumerate(([0., 0.], [5., 0.])):
            ekf = CTRVEKF().initialize(xy)
            ekf.predict(.5)
            candidates.append(dict(ekf=ekf, label=0 if labels is None else labels[i],
                prediction=predictions[i], observation_count=3, age=0.))
        model = types.SimpleNamespace(evo_cfg={})
        pending = PosteriorDynamicsLoss(model, predictions.sum()*0.,
            {0:dict(timestamp=1.5, candidates=candidates)},
            dict(ekf_seconds=0., unavailable_dyn_target_count=0), time.perf_counter())
        xy = torch.as_tensor(future, dtype=torch.float32).clone().requires_grad_()
        boxes = torch.cat([xy, torch.zeros(len(xy), 9)], -1).unsqueeze(0)
        cls = torch.full((1, len(xy), 10), -5., requires_grad=True)
        with torch.no_grad(): cls[..., 0] = 5.
        detections = dict(prediction=[boxes], classification=[cls])
        data = dict(next_img_metas=[dict(timestamp=1.5, T_global=np.eye(4))])
        return pending, detections, data, predictions, xy, cls

    def test_future_association_one_to_one_class_and_distance_gates(self):
        pending, det, data, prediction, xy, cls = self.pending([[.1, 0.], [.2, 0.], [100., 0.]])
        pending.model.evo_cfg['ekf_max_association_distance'] = 1.
        loss = pending.finish(det, data)
        self.assertEqual(pending.stats['matched_dyn_count'], 1)
        loss.backward()
        self.assertGreater(float(prediction.grad[0].abs().sum()), 0.)
        self.assertEqual(float(prediction.grad[1].abs().sum()), 0.)
        self.assertIsNone(xy.grad)
        self.assertIsNone(cls.grad)
        pending, det, data, *_ = self.pending([[.1, 0.], [5.1, 0.]], labels=[1, 0])
        pending.finish(det, data)
        self.assertEqual(pending.stats['matched_dyn_count'], 1)

    def test_matching_does_not_depend_on_nn_prediction(self):
        recorded = []
        for shift in (0., 1000.):
            pred = torch.tensor([[1.+shift, 1.], [9.-shift, 1.]], requires_grad=True)
            pending, det, data, *_ = self.pending([[5.2, 0.], [.1, 0.]], pred)
            def capture(p, t, mask):
                recorded.append(t.detach().clone())
                return compute_dynamics_loss(p, t, mask)
            with patch(PREFIX+'posterior.compute_dynamics_loss', side_effect=capture):
                pending.finish(det, data)
        torch.testing.assert_close(recorded[0], recorded[1], rtol=0, atol=0)

    def test_world_transform_uses_next_pose(self):
        pending, det, data, *_ = self.pending([[-9.9, 0.], [-4.8, 0.]])
        data['next_img_metas'][0]['T_global'][0, 3] = 10.
        loss = pending.finish(det, data)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(pending.stats['matched_dyn_count'], 2)

    def test_missing_wrong_time_low_confidence_and_nonfinite_skip(self):
        for condition in ('missing', 'wrong_time', 'low_confidence', 'nonfinite'):
            pending, det, data, prediction, *_ = self.pending([[.1, 0.]])
            if condition == 'missing': det = None
            elif condition == 'wrong_time': data['next_img_metas'][0]['timestamp'] = 2.
            elif condition == 'low_confidence': det['classification'] = [torch.full((1, 1, 10), -10.)]
            else: det['prediction'] = [torch.full((1, 1, 11), float('nan'))]
            loss = pending.finish(det, data)
            self.assertEqual(float(loss), 0.)
            loss.backward()
            torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))


class RegressionTests(unittest.TestCase):
    def test_v1_prior_matches_pre_edit_values_gradients_selections_and_rng(self):
        old = baseline_module()
        for invalid_history in (False, True):
            results = []
            for module in (old, importlib.import_module(PREFIX+'dynamics_consistency')):
                outputs, data = synthetic_outputs(), history_data()
                if invalid_history: data['dynamics_context'][0]['has_valid_next_frame'] = False
                model = harness(outputs)
                rng = torch.get_rng_state().clone()
                with patch.object(module, 'HistoricalPerception') as teacher:
                    teacher.return_value.side_effect = stationary
                    loss = module.dynamics_loss(model, outputs, data)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                grads = torch.autograd.grad(loss, [outputs[0]['prediction'][-1], outputs[2]['prediction'][-1]])
                results.append((loss.detach(), *grads))
            for a, b in zip(*results): torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_evo_source_unchanged_and_full_forward_evo_gradient_exact(self):
        old_source = (BASE/'sparsedrive.py.txt').read_text()
        new_source = (ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py').read_text()
        def method_source(source):
            node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == 'get_evo_loss')
            return ast.get_source_segment(source, node)
        self.assertEqual(method_source(old_source), method_source(new_source))
        results = []
        for target in ('prior', 'posterior'):
            outputs, data = synthetic_outputs(), history_data()
            model = model_for(outputs, target)
            with patch(PREFIX+'dynamics_consistency.HistoricalPerception') as teacher:
                teacher.return_value.side_effect = stationary
                losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **data)
            self.assertEqual(model.feature_calls, 2)
            self.assertEqual(model.head.calls, 1)  # future uses only the isolated copy
            self.assertEqual(int(model.head.bn.num_batches_tracked), 1)
            self.assertEqual(len(model.head._forward_hooks), 0)
            grads = torch.autograd.grad(losses['loss_evo'],
                [outputs[0]['prediction'][-1], outputs[2]['prediction'][-1]], retain_graph=True)
            results.append((losses['loss_evo'], losses['map_loss'], losses['planning_loss'], *grads))
            if target == 'posterior':
                self.assertGreater(model.dynamics_diagnostics['matched_dyn_count'], 0)
                dyn_grads = torch.autograd.grad(losses['loss_dyn'],
                    [outputs[0]['prediction'][-1], outputs[2]['prediction'][-1]])
                self.assertTrue(all(float(g.abs().sum()) > 0 for g in dyn_grads))
        for a, b in zip(*results): torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_capture_detaches_future_output_and_removes_hook_on_exception(self):
        head = Head(synthetic_outputs())
        before = torch.get_rng_state().clone()
        with CaptureNextDetections(head) as capture:
            isolated = copy.deepcopy(head).eval()
            output = isolated([], {})
        self.assertEqual(capture.calls, 1)
        self.assertFalse(capture.detections['prediction'][-1].requires_grad)
        torch.testing.assert_close(capture.detections['prediction'][-1], output[0]['prediction'][-1], rtol=0, atol=0)
        self.assertEqual(len(head._forward_hooks), 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with self.assertRaises(RuntimeError):
            with CaptureNextDetections(head): raise RuntimeError('inference failure')
        self.assertEqual(len(head._forward_hooks), 0)

    def test_mixed_entropy_batch_skips_low_sample_history_and_gradient(self):
        outputs, data = synthetic_outputs(), history_data()
        outputs[3]['classification'][-1][0, 0, :6] = torch.tensor([100., -100., -100., -100., -100., -100.])
        model = model_for(outputs, 'posterior')
        with patch(PREFIX+'dynamics_consistency.HistoricalPerception') as teacher:
            teacher.return_value.side_effect = stationary
            losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **data)
            self.assertEqual(teacher.return_value.call_count, 1)
        losses['loss_dyn'].backward()
        grad = outputs[2]['prediction'][-1].grad
        self.assertEqual(float(grad[0].abs().sum()), 0.)
        self.assertGreater(float(grad[1].abs().sum()), 0.)

    def test_disabled_and_zero_weight_never_capture_or_prepare(self):
        for flags in (dict(enable_dynamics_loss=False), dict(lambda_dyn=0.)):
            outputs = synthetic_outputs()
            model = model_for(outputs, 'posterior')
            model.evo_cfg.update(flags)
            with patch(PREFIX+'prepare_posterior_dynamics', side_effect=AssertionError('must skip')), \
                 patch(PREFIX+'CaptureNextDetections', side_effect=AssertionError('must skip')):
                losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **history_data())
            self.assertNotIn('loss_dyn', losses)

    def test_all_low_entropy_scene_end_and_short_history_have_zero_dyn_gradient(self):
        for condition in ('low_entropy', 'scene_end', 'short_history', 'missing_next'):
            outputs, data = synthetic_outputs(), history_data()
            if condition == 'low_entropy':
                outputs[3]['classification'][-1][:, 0, :6] = torch.tensor([100., -100., -100., -100., -100., -100.])
                data.pop('dynamics_context')
            elif condition == 'missing_next':
                data.pop('next_img')
            else:
                for context in data['dynamics_context']:
                    if condition == 'scene_end': context['has_valid_next_frame'] = False
                    else: context['history'] = context['history'][:2]
            model = model_for(outputs, 'posterior')
            with patch(PREFIX+'dynamics_consistency.HistoricalPerception') as teacher:
                teacher.return_value.side_effect = stationary
                losses = SparseDrive.forward_train(model, torch.zeros(2, 1), **data)
                if condition != 'missing_next': self.assertEqual(teacher.call_count, 0)
            self.assertEqual(float(losses['loss_dyn']), 0.)
            losses['loss_dyn'].backward()
            torch.testing.assert_close(outputs[2]['prediction'][-1].grad,
                                       torch.zeros_like(outputs[2]['prediction'][-1]))

    def test_v2_config_only_changes_target_and_preserves_v1_files(self):
        from mmcv import Config
        import hashlib
        a = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v1.py'))
        b = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v2.py'))
        self.assertEqual(b.model.evo_cfg.pop('dynamics_target'), 'posterior')
        # V2 evaluation reports Planning only; these switches do not alter training.
        for mode in (b.eval_mode, b.evaluation.eval_mode):
            self.assertFalse(mode.with_det)
            self.assertFalse(mode.with_motion)
            mode.with_det = True
            mode.with_motion = True
        self.assertEqual(a._cfg_dict, b._cfg_dict)
        manifest = json.loads((BASE/'manifest.json').read_text())
        for path, digest in manifest['files'].items():
            if path.endswith(('sparsedrive.py', 'dynamics_consistency.py')): continue
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(), digest, path)

    def test_v2_launcher_uses_posterior_config_with_same_update_budget(self):
        import os
        import shlex
        import subprocess
        from mmcv import Config, DictAction
        env = os.environ.copy()
        for key in ('SAMPLES_PER_GPU', 'MAX_ITERS', 'EPOCHS', 'SEED'):
            env.pop(key, None)
        env['CUDA_VISIBLE_DEVICES'] = '0,1'
        output = subprocess.check_output(['bash', str(ROOT/'scripts/train_ctrv_v2.sh'), '--dry-run'],
            env=env, cwd='/tmp', text=True)
        args = shlex.split(output.splitlines()[-1])
        cfg = Config.fromfile(str(ROOT/args[args.index('tools/train.py')+1]))
        cfg.merge_from_dict({k:DictAction._parse_iterable(v)
            for k,v in (x.split('=',1) for x in args[args.index('--cfg-options')+1:])})
        self.assertEqual(cfg.model.evo_cfg.dynamics_target, 'posterior')
        self.assertEqual(cfg.model.evo_cfg.loss_weight, .5)
        self.assertEqual(cfg.total_batch_size, 12)
        self.assertEqual(cfg.runner.max_iters, 12540)
        self.assertEqual(cfg.optimizer.lr, 7.5e-5)
        self.assertEqual(args[args.index('--seed')+1], '0')


if __name__ == '__main__':
    unittest.main()
