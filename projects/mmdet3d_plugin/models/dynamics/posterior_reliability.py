"""Optional reliability-weighted V2 posterior supervision.

The historical teacher, current query-to-track map, future association and EKF
update are the existing V2 pipeline. This module changes only which associated
posterior targets are used and their detached scalar weights.
"""
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmcv.runner import HOOKS, Hook

from .agent_track_bank import associate
from .dynamics_consistency import prepare_posterior_dynamics
from .posterior import PosteriorDynamicsLoss, next_observations


def normalized_innovation_squared(ekf, observation):
    """Compute the 2D NIS from the *prior*, before the future measurement update."""
    z = np.asarray(observation, dtype=np.float64)
    innovation = z - ekf.x[:2]
    s = ekf.P[:2, :2] + ekf.R
    if (z.shape != (2,) or not np.isfinite(innovation).all()
            or not np.isfinite(s).all() or np.linalg.eigvalsh(s).min() <= 0):
        raise FloatingPointError('Invalid EKF innovation covariance or observation')
    value = float(innovation @ np.linalg.solve(s, innovation))
    if not np.isfinite(value):
        raise FloatingPointError('Non-finite normalized innovation')
    return max(value, 0.)


def posterior_covariance_weight(ekf, reference_variance):
    """Bounded detached reliability score from posterior BEV position variance.

    The reference variance is in m^2; posterior variance is trace(P_xy)/2.
    With a fixed Q/R this measures model uncertainty, not the innovation.
    """
    reference = float(reference_variance)
    variance = float(np.trace(ekf.P[:2, :2]) / 2.)
    if (not np.isfinite(reference) or reference <= 0 or
            not np.isfinite(variance) or variance < 0):
        raise ValueError('Reliability reference and posterior variance must be finite')
    return reference / (reference + variance), variance


def reliability_weighted_l1(predicted, targets, weights):
    """Mean coordinate L1 per accepted agent, with detached posterior and weights.

    Divide by the accepted-agent count, not the sum of weights: uncertain
    targets really reduce the total dynamics gradient. With unit weights this
    equals the original V2 F.l1_loss exactly.
    """
    if predicted.ndim != 2 or predicted.shape[-1] != 2 or targets.shape != predicted.shape:
        raise ValueError('Expected matching [agents, 2] BEV positions')
    if weights.shape != predicted.shape[:-1]:
        raise ValueError('Expected one reliability weight per agent')
    if not predicted.numel():
        return predicted.float().sum() * 0.
    w = weights.detach().float()
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()) or bool((w > 1).any()):
        raise ValueError('Reliability weights must be finite and in [0, 1]')
    per_agent = (predicted.float() - targets.detach().float()).abs().mean(-1)
    return (per_agent * w).sum() / predicted.shape[0]


class ReliablePosteriorDynamicsLoss(PosteriorDynamicsLoss):
    """Use V2's detached future observations with NIS filtering and P+ weighting."""

    def finish(self, detections, data):
        cfg, stats = self.model.evo_cfg, self.stats
        gate = float(cfg.get('dynamics_reliability_nis_threshold', 5.99))
        reference = float(cfg.get('dynamics_covariance_reference_variance', 2.))
        if not np.isfinite(gate) or gate <= 0 or not np.isfinite(reference) or reference <= 0:
            raise ValueError('NIS threshold and covariance reference must be finite and positive')
        predictions, targets, weights = [], [], []
        candidate_count = sum(len(s['candidates']) for s in self.samples.values())
        stats.update(active_samples=0, prior_variance_sum=0., track_observation_sum=0.,
                     track_age_sum=0., posterior_candidate_count=candidate_count,
                     posterior_association_count=0, posterior_update_rejection_count=0,
                     posterior_variance_sum=0., nis_rejection_count=0, nis_sum=0.,
                     reliability_weight_sum=0., unweighted_raw_loss_dyn=0.,
                     dynamics_target='posterior_reliability')
        metas = data.get('next_img_metas', [])
        before = time.perf_counter()
        for b, sample in self.samples.items():
            if detections is None or b >= len(metas):
                continue
            meta = metas[b]
            timestamp = float(meta.get('timestamp', float('nan')))
            if not np.isfinite(timestamp) or abs(timestamp-sample['timestamp']) > cfg.get('ekf_time_tolerance', .05):
                continue
            xy, labels = next_observations(detections, b, meta, cfg)
            candidates = sample['candidates']
            pairs = associate(xy, labels, candidates, cfg.get('ekf_association_gate', 9.21),
                              cfg.get('ekf_max_association_distance', 6.))
            stats['posterior_association_count'] += len(pairs)
            matches = 0
            for observation, track_index in pairs:
                candidate = candidates[track_index]
                ekf = candidate['ekf']  # already an independent V2 prediction copy
                try:
                    nis = normalized_innovation_squared(ekf, xy[observation])
                except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                    stats['posterior_update_rejection_count'] += 1
                    continue
                if nis > gate:
                    stats['nis_rejection_count'] += 1
                    continue
                if not bool(torch.isfinite(candidate['prediction']).all()):
                    stats['posterior_update_rejection_count'] += 1
                    continue
                try:
                    ekf.update(xy[observation])
                    weight, variance = posterior_covariance_weight(ekf, reference)
                except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                    stats['posterior_update_rejection_count'] += 1
                    continue
                predictions.append(candidate['prediction'])
                targets.append(ekf.x[:2].copy())
                weights.append(weight)
                stats['nis_sum'] += nis
                stats['reliability_weight_sum'] += weight
                stats['prior_variance_sum'] += float(np.trace(ekf.get_prior_covariance()) / 2.)
                stats['posterior_variance_sum'] += variance
                stats['track_observation_sum'] += candidate['observation_count']
                stats['track_age_sum'] += candidate['age']
                matches += 1
            stats['active_samples'] += int(matches > 0)
        stats['ekf_seconds'] += time.perf_counter() - before
        stats['unavailable_dyn_target_count'] += candidate_count - len(targets)
        stats['posterior_rejection_count'] = candidate_count - len(targets)
        stats['valid_agents'] = stats['matched_dyn_count'] = len(targets)
        if predictions:
            predicted = torch.stack(predictions)
            target = torch.as_tensor(np.stack(targets), device=predicted.device, dtype=torch.float32)
            weight_tensor = torch.as_tensor(weights, device=predicted.device, dtype=torch.float32)
            loss = reliability_weighted_l1(predicted, target, weight_tensor)
            stats['unweighted_raw_loss_dyn'] = float(F.l1_loss(
                predicted.detach().float(), target.detach()).item())
        else:
            loss = self.zero  # connected zero, identical graph contract to V2
        stats['raw_loss_dyn'] = float(loss.detach())
        stats['weighted_loss_dyn'] = stats['raw_loss_dyn'] * cfg.get('lambda_dyn', .1)
        stats['total_seconds'] = time.perf_counter() - self.started
        self.model.dynamics_diagnostics = stats
        return loss


def prepare_reliable_posterior_dynamics(model, outputs, data):
    """Reuse V2 preparation unchanged; replace only the detached target rule."""
    pending = prepare_posterior_dynamics(model, outputs, data)
    return ReliablePosteriorDynamicsLoss(pending.model, pending.zero,
                                         pending.samples, pending.stats, pending.started)


def reliability_metrics(stats, device):
    """DDP-safe additive diagnostics, independent of the optimizer and loss dict."""
    accepted = stats.get('matched_dyn_count', 0)
    values = [stats.get('batch_size', 0), stats.get('posterior_candidate_count', 0),
              stats.get('posterior_association_count', 0), stats.get('nis_rejection_count', 0),
              accepted, stats.get('reliability_weight_sum', 0.), stats.get('nis_sum', 0.),
              stats.get('posterior_variance_sum', 0.),
              stats.get('unweighted_raw_loss_dyn', 0.) * accepted]
    vector = torch.tensor(values, device=device, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(vector, op=dist.ReduceOp.SUM)
    batch, candidates, associated, rejected, matched, weight_sum, nis_sum, var_sum, raw_sum = vector.tolist()
    divide = lambda a, b: a / b if b else 0.
    return dict(dyn_rel_candidate_count=candidates, dyn_rel_association_count=associated,
                dyn_rel_nis_rejection_count=rejected,
                dyn_rel_nis_rejection_rate=divide(rejected, associated),
                dyn_rel_matched_per_sample=divide(matched, batch),
                dyn_rel_weight_mean=divide(weight_sum, matched),
                dyn_rel_nis_mean=divide(nis_sum, matched),
                dyn_rel_posterior_variance=divide(var_sum, matched),
                dyn_rel_unweighted_l1=divide(raw_sum, matched))


@HOOKS.register_module()
class CTRVPosteriorReliabilityDiagnosticsHook(Hook):
    """Optional logging hook used only by the new experiment config."""
    def after_train_iter(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        cfg = getattr(model, 'evo_cfg', {})
        if (not cfg.get('enable_dynamics_loss', False)
                or cfg.get('lambda_dyn', .1) == 0.
                or cfg.get('dynamics_target') != 'posterior_reliability'):
            return
        stats = getattr(model, 'dynamics_diagnostics', None)
        if stats is None:
            return
        device = next(model.parameters()).device
        if dist.is_available() and dist.is_initialized() and dist.get_backend() == 'gloo':
            device = torch.device('cpu')
        runner.log_buffer.update(reliability_metrics(stats, device), 1)
