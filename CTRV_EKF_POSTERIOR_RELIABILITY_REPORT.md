# CTRV-EKF V2: Independent Posterior Reliability Ablation

Date: 2026-12-10. Branch: `feat/ctrv-ekf-v2-reliability`.
The original V1/V2 configurations, `get_evo_loss()`, checkpoints and outputs are unchanged.

## Objective

This opt-in variant retains V2's five-frame scene-local, model-perception CTRV-EKF;
Planning entropy trigger; Top-K=20 vehicle query selection; t-time query-to-track
mapping; and one-to-one t+1 EKF-prior-to-detection association. The next-frame
model observation and EKF target remain detached. It changes only target
acceptance and the independent `loss_dyn` term. The existing `loss_evo` remains
at its original 0.5 weight and is computed in the same function as before.

For an accepted track, before calling `ekf.update(z)`, calculate

\[
\nu_i=z_{t+1}^i-H\mu_{t+1|t}^i,\quad
S_i=H P_{t+1|t}^iH^\top+R,\quad
r_i=\nu_i^\top S_i^{-1}\nu_i.
\]

The original association gate is unchanged at 9.21. The extra reliability
filter accepts only `r_i <= 5.99`, an initial two-dimensional 95% chi-square
reference. Accepted filters receive the normal t+1 position update, then

\[
\sigma_{i,+}^2=\tfrac12\operatorname{tr}P_{i,+}^{xy},\qquad
w_i=\frac{\sigma_{\rm ref}^2}{\sigma_{\rm ref}^2+\sigma_{i,+}^2},\qquad
\mathcal L_{\rm dyn}=\frac{1}{|V|}\sum_{i\in V}w_i\,
\operatorname{L1}(\hat p^{NN,i}_{t+1|t},\operatorname{sg}(\mu^{EKF,+,i}_{t+1})).
\]

The config starts with `sigma_ref^2 = 2.0 m^2`, `lambda_dyn = 0.01`. L1 is the
per-agent mean of two absolute coordinate errors, then averaged over accepted
agents. Weight and target are detached. If none is accepted, the loss is a
computation-graph-connected zero. Dividing by `|V|`, rather than `sum(w_i)`,
means lower reliability actually reduces the total dynamics gradient.

**Interpretation:** With fixed Q/R, posterior covariance is *not* a direct
measurement of model-versus-observation disagreement; NIS measures that
residual. Neither statistic proves pseudo-label correctness, especially after
an erroneous association. This is an experimental heuristic, not a calibrated
probability or a demonstrated performance gain.

## Isolation

- New module: `projects/mmdet3d_plugin/models/dynamics/posterior_reliability.py`.
- The only change to `SparseDrive.forward_train()` is an extra
  `dynamics_target='posterior_reliability'` dispatch. Original `prior` and
  `posterior` branches and the body of `get_evo_loss()` remain unchanged.
- New training/evaluation configs inherit the existing Top-20, R=[2,2],
  lambda=0.01, history threshold=0.35 experiment. Training has the same
  Singapore Stage 2 checkpoint, Boston split, Evo 0.5, seed 0, global batch
  12, LR 7.5e-5 and 12,540 optimizer steps. Only the new loss target rule,
  its two hyperparameters and a detached logging hook differ.
- New launchers use fresh timestamped work directories and refuse an
  existing output directory. No previous checkpoint is overwritten.
- The extra DDP-reduced log keys begin with `dyn_rel_`: candidate count,
  association count, NIS rejection count/rate, accepted agents per sample,
  mean reliability weight, accepted NIS, posterior variance and unweighted
  L1. The existing `loss_dyn` key remains the lambda-weighted new objective.

## Verification actually performed

| Check | Result |
|---|---|
| V2 + new unit tests | 34 passed with `unittest` |
| Existing V1 suite | 41 passed with `unittest` |
| Original Evo numerical/gradient regression | Exact equality on fixed-output replay |
| V1/V2 default dispatch | Preserved by unit tests and config diff |
| FP16 tensor gradient | Finite, target and weight detached |
| Two-GPU FP16 DDP training | 2 optimizer steps completed in a new work dir |
| DDP step coverage | Both random smoke batches had zero reliable EKF tracks; they tested the connected zero path only |
| Real active sample | FP32 forward/backward on Boston validation index 1711 with saved V2 checkpoint, no optimizer step |
| Active sample coverage | 16 candidates, 16 associations, 0 additional NIS rejections, 16 accepted |
| Active sample weight | Mean 0.66318; unweighted raw L1 0.115217; reliability-weighted raw L1 0.075748 |
| Active sample weighted loss | `loss_dyn = 0.00075748` at lambda=0.01 |
| Active sample gradient norms | Backbone 0.10499; Neck 0.02127; Detection 0.14505; Motion/Planning 0.00590 |

DDP log: `work_dirs/ctrv_v2_posterior_reliability/smoke_20261210_2gpu_2step/console.log`.
Active-sample JSON: `work_dirs/ctrv_v2_posterior_reliability/active_smoke_20261210_index1711.json`.
The positive gradient test used FP32 train mode, because it was a stand-alone
single-sample probe; it is not an exact FP16 DDP replay. No full training or
Planning L2/collision evaluation was performed for this new variant.

## Commands

```bash
# Preview configuration and fresh output path.
bash scripts/train_ctrv_v2_posterior_reliability.sh --dry-run

# Full training. Default: GPUs 0,1; global batch 12; seed 0; 12,540 steps.
bash scripts/train_ctrv_v2_posterior_reliability.sh

# After training, evaluate planning L2/collision with the same rescore fix.
bash scripts/test_ctrv_v2_posterior_reliability.sh work_dirs/ctrv_v2_posterior_reliability/<run_id>

# Unit tests.
../Anaconda/envs/sparsedrive/bin/python -m unittest discover -s tests/ctrv_v2 -p 'test*.py' -q
```

The new confidence weight decreases effective Dynamics strength. A fair
method analysis should compare against a plain V2 run with matched effective
lambda and monitor valid-agent counts. Previous full-output audit found that
9.21-to-5.99 changed only one of 7,966 associations, so the NIS filter may
have little effect with the current fixed R and detection distribution.
