"""Detached t+1 EKF measurement correction using the existing Evo perception."""
import copy
import time
import numpy as np
import torch

from .agent_track_bank import associate
from .dynamics_consistency import compute_dynamics_loss, to_world


class CaptureNextDetections:
    """A scoped read-only hook, copied into Evo's isolated deepcopy of the head.

    Python function closures survive deepcopy unchanged. Only the final detached
    detection tensors are retained. No extra inference, RNG draw, output change,
    or live memory/BN update is performed. The live hook is always removed.
    """
    def __init__(self, head):
        self.head = head
        self.detections = None
        self.handle = None
        self.calls = 0

    def __enter__(self):
        def capture(module, inputs, output):
            if module is self.head or module.training:
                return
            det = output[0]
            self.detections = {
                key: [det[key][-1].detach()] for key in ('prediction', 'classification')}
            self.calls += 1
            # Hooks must return None: the original output is left untouched.
        self.handle = self.head.register_forward_hook(capture)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def predict_track_copy(bank, track, timestamp):
    """Same prior transition/gate as V1, retaining the full independent filter."""
    dt = float(timestamp) - bank.time
    if dt <= 0 or dt > bank.cfg.get('ekf_max_prediction_dt', 1.5):
        return None
    ekf = copy.deepcopy(track['ekf'])
    try:
        ekf.predict(dt)
        if np.linalg.eigvalsh(ekf.get_prior_covariance()).max() > bank.cfg.get('ekf_max_position_variance', 25.):
            return None
        return dict(ekf=ekf, label=track['label'])
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


@torch.no_grad()
def next_observations(detections, b, meta, cfg):
    """Existing Evo confidence threshold, vehicle classes, world BEV positions."""
    scores, labels = detections['classification'][-1][b].detach().float().sigmoid().max(-1)
    boxes = detections['prediction'][-1][b].detach().float()
    vehicles = labels.new_tensor(cfg.get('dynamics_vehicle_class_ids', [0, 1, 2, 3, 4]))
    valid = (scores > cfg.get('PSEUDO_LABEL_THRESHOLD', .4))
    valid &= (labels[:, None] == vehicles).any(-1)
    xy = to_world(boxes[:, :2], meta['T_global'])
    valid &= torch.isfinite(xy).all(-1)
    return xy[valid].cpu().double().numpy(), labels[valid].cpu().numpy()


class PosteriorDynamicsLoss:
    """Local prepared candidates; finish once t+1 observations actually exist.

    Query->track mapping was established at t. Future detection->track mapping
    uses predicted EKF states, class gates and Hungarian matching, never NN future
    positions. Only these detached filter copies receive the t+1 measurement.
    """
    def __init__(self, model, zero, samples, stats, started):
        self.model, self.zero, self.samples = model, zero, samples
        self.stats, self.started = stats, started

    def finish(self, detections, data):
        cfg, stats = self.model.evo_cfg, self.stats
        predictions, targets = [], []
        candidate_count = sum(len(s['candidates']) for s in self.samples.values())
        stats.update(active_samples=0, prior_variance_sum=0., track_observation_sum=0.,
                     track_age_sum=0., posterior_candidate_count=candidate_count,
                     posterior_association_count=0, posterior_update_rejection_count=0,
                     posterior_variance_sum=0., dynamics_target='posterior')
        metas = data.get('next_img_metas', [])
        before = time.perf_counter()
        for b, sample in self.samples.items():
            if detections is None or b >= len(metas):
                continue
            meta = metas[b]
            # Refuse a different future frame, even if its detections look close.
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
                ekf = candidate['ekf']
                try:
                    ekf.update(xy[observation])
                except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                    stats['posterior_update_rejection_count'] += 1
                    continue
                predictions.append(candidate['prediction'])
                targets.append(ekf.x[:2].copy())
                stats['prior_variance_sum'] += float(np.trace(ekf.get_prior_covariance())/2)
                stats['posterior_variance_sum'] += float(np.trace(ekf.P[:2, :2])/2)
                stats['track_observation_sum'] += candidate['observation_count']
                stats['track_age_sum'] += candidate['age']
                matches += 1
            stats['active_samples'] += int(matches > 0)
        stats['ekf_seconds'] += time.perf_counter() - before
        # Preparation counted valid priors; the final valid set requires t+1 matches.
        stats['unavailable_dyn_target_count'] += candidate_count-len(targets)
        stats['posterior_rejection_count'] = candidate_count-len(targets)
        stats['valid_agents'] = stats['matched_dyn_count'] = len(targets)
        if predictions:
            predicted = torch.stack(predictions)
            target = torch.as_tensor(np.stack(targets), device=predicted.device, dtype=torch.float32)
            loss = compute_dynamics_loss(predicted, target,
                torch.ones(len(targets), device=predicted.device, dtype=torch.bool))
        else:
            loss = self.zero
        stats['raw_loss_dyn'] = float(loss.detach())
        stats['weighted_loss_dyn'] = stats['raw_loss_dyn'] * cfg.get('lambda_dyn', .1)
        stats['total_seconds'] = time.perf_counter() - self.started
        self.model.dynamics_diagnostics = stats
        return loss
