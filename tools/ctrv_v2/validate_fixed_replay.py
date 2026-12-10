"""Exact fixed-output regression, including real historical model observations.

This isolates code changes from nondeterministic CUDA forwards. Map/Planning
values are frozen from the golden batch; this is not a fresh GT-loss evaluation.
"""
import argparse
import ast
import copy
import importlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools/ctrv_v1'))
import torch
from torch import nn
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
from capture_baseline import seed, make_batch
from replay_fixed_outputs import exact, run as disabled_replay
from projects.mmdet3d_plugin.models.sparsedrive import SparseDrive
from projects.mmdet3d_plugin.models.dynamics.dynamics_consistency import (
    HistoricalPerception, selected_predictions)


class ReplayHead(nn.Module):
    def __init__(self, outputs, pseudo, losses):
        super().__init__()
        self.outputs, self.pseudo, self.losses = outputs, pseudo, losses

    def forward(self, *args):
        return self.outputs if self.training else (self.pseudo, None, None, None, None)

    def loss(self, *args):
        return self.losses.copy()


def old_implementations():
    base = ROOT/'tests/ctrv_v2/baseline'
    mod = types.ModuleType('pre_v2_dynamics')
    mod.__package__ = 'projects.mmdet3d_plugin.models.dynamics'
    exec(compile((base/'dynamics_consistency.py.txt').read_text(), 'pre_v2', 'exec'), mod.__dict__)
    tree = ast.parse((base/'sparsedrive.py.txt').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SparseDrive')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward_train')
    ns = vars(importlib.import_module('projects.mmdet3d_plugin.models.sparsedrive')).copy()
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'pre_v2_forward', 'exec'), ns)
    return mod, ns['forward_train']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--golden', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(str(ROOT/'projects/configs/sparsedrive_small_stage2_ctrv_v1.py'))
    seed()
    model = build_detector(cfg.model).cuda().train()
    load_checkpoint(model, cfg.load_from, map_location='cpu', strict=False)
    _, batch = make_batch(cfg)
    # Reproduce current-frame BN observation before obtaining isolated history.
    with torch.no_grad(): model.extract_feat(batch['img'], True, batch)
    teacher = HistoricalPerception(model)
    sequences = [teacher(c['history'], cfg.model.evo_cfg) for c in batch['dynamics_context']]
    contexts = [{**c, 'history': [dict(scene_token=f['scene_token'], img_metas=f['img_metas'])
                                for f in c['history']]} for c in batch['dynamics_context']]
    del teacher, model, batch
    torch.cuda.empty_cache()
    golden = torch.load(args.golden, map_location='cpu')
    golden['losses'] = {k:v for k,v in golden['losses'].items() if k != 'loss_dyn'}
    old, old_forward = old_implementations()
    module = importlib.import_module('projects.mmdet3d_plugin.models.dynamics.dynamics_consistency')

    def replay(version, target):
        det, motion = copy.deepcopy(golden['det_output']), copy.deepcopy(golden['motion'])
        det['prediction'][-1].requires_grad_()
        motion['prediction'][-1].requires_grad_()
        outputs = (det, None, motion, golden['plan_output'], golden['diagnostics'])
        data = {**golden['input_data'], 'next_img': torch.zeros(len(contexts), 1),
                'dynamics_context': contexts}
        settings = dict(cfg.model.evo_cfg, dynamics_target=target)
        fake = types.SimpleNamespace(evo_cfg=settings,
            head=ReplayHead(outputs, golden['pseudo_detection'],
                            {k:v for k,v in golden['losses'].items() if k != 'loss_evo'}),
            extract_feat=lambda *a: (None, None) if len(a)>1 else None)
        record = dict(pairs=[])
        original_l1 = torch.nn.functional.l1_loss
        def evo(*arguments):
            def l1(p, t, *a, **kw):
                record['pairs'].append((p.detach().clone(), t.detach().clone()))
                return original_l1(p, t, *a, **kw)
            with patch('torch.nn.functional.l1_loss', side_effect=l1):
                result = SparseDrive.get_evo_loss(fake, *arguments)
            record['raw_evo'] = result['loss_evo']
            return result
        fake.get_evo_loss = evo
        factory = lambda *a: lambda frames, c: sequences[0]
        with patch.object(old, 'HistoricalPerception', side_effect=factory), \
             patch.object(module, 'HistoricalPerception', side_effect=factory), \
             patch('projects.mmdet3d_plugin.models.dynamics.dynamics_loss',
                   side_effect=old.dynamics_loss if version == 'old' else module.dynamics_loss):
            forward = old_forward if version == 'old' else SparseDrive.forward_train
            losses = forward(fake, torch.zeros(len(contexts), 1), **data)
        params = [det['prediction'][-1], motion['prediction'][-1]]
        record.update(losses=losses,
            evo_gradients=torch.autograd.grad(record['raw_evo'], params, retain_graph=True),
            total_gradients=torch.autograd.grad(sum(losses.values()), params, retain_graph=True),
            selections=[selected_predictions(outputs, b, settings)[:2] for b in range(len(contexts))])
        return record, getattr(fake, 'dynamics_diagnostics', {})

    before, _ = replay('old', 'prior')
    after, _ = replay('new', 'prior')
    exact(before, after)
    posterior, stats = replay('new', 'posterior')
    for key in ('raw_evo', 'pairs', 'selections', 'evo_gradients'):
        exact(before[key], posterior[key])
    for key, value in before['losses'].items():
        if key != 'loss_dyn': exact(value, posterior['losses'][key])
    controls = []
    for weight in (0., .5, 1.):
        for flags in (dict(enable_dynamics_loss=False), dict(enable_dynamics_loss=True, lambda_dyn=0.)):
            exact(disabled_replay(golden, True, flags, weight),
                  disabled_replay(golden, False, flags, weight))
            controls.append(dict(evo_weight=weight, flags=flags, bitwise_equal=True))
    result = dict(v1_prior_values_and_output_gradients_bitwise_equal=True,
        evo_prior_vs_posterior_values_gradients_pairs_topk_modes_bitwise_equal=True,
        frozen_map_planning_values_equal=True, disabled_controls=controls,
        prior_loss=float(before['losses']['loss_dyn']),
        posterior_loss=float(posterior['losses']['loss_dyn']),
        posterior_matched_agents=stats.get('matched_dyn_count', 0),
        historical_observation_counts=[[len(xy) for _,xy,_ in s] for s in sequences],
        limitation='Fixed real outputs/history observations. Map/Planning values frozen. '
                   'Does not assert deterministic independent full CUDA forwards.')
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
