# Stage2 v3 matching quality and robustness

This figure is measured diagnostic output for **Stage2 v3**, not the previous OEL-AD adapted checkpoint and not the synthetic illustration.

Reference pickle: `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/stage2_v3/eval_boston_20261106_223042_427376_CST/run/results.pkl`

Checkpoint: `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/ckpt/nuscenes_boston_sg_split_v3/sparsedrive_stage2.pth`

The reference pickle omits attention weights, raw query identities and the detached copied-head detections required by `get_evo_loss()`. This run therefore applies the original matching code to additional frozen eval-mode FP16 inference of the same checkpoint and test configuration. It is a companion diagnostic replay, not direct extraction of missing tensors from the saved pickle. No adaptation or optimizer update is performed.

The Boston custom evaluation has 94 scenes / 3,727 frames. The primary matching cohort contains 3,633 real adjacent pairs; 94 scene-terminal self-copies are separately reported. The checkpoint's recorded training split contains all 3,727 evaluation samples, so the plot is **not independent held-out robustness evidence for OEL-AD**.

## Measured results

| Metric | Nearest Neighbor | Hungarian |
| --- | --- | --- |
| Matching precision (%) | 99.5525 | 99.6680 |
| Overall matching coverage (%) | 74.8582 | 71.8882 |
| Matchable-agent coverage (%) | 98.9468 | 98.1923 |
| Duplicate target rate (%) | 4.3730 | 0.0000 |
| Empty-match rate (%) | 0.3303 | 0.3303 |
| Correct / evaluable | 19355 / 19442 | 19212 / 19276 |
| Unverifiable output matches | 7754 | 6841 |
| Output matches / selected queries | 27196 / 36330 | 26117 / 36330 |
| Triggered real-next frames | 3633 | 3633 |
| Duplicate detections / unique used detections | 1133 / 25909 | 0 / 26117 |

| Separation | NN correct/evaluable | H correct/evaluable | Precision % NN/H | Coverage % NN/H |
| --- | --- | --- | --- | --- |
| 0–2 m | 495/513 | 491/508 | 96.49/96.65 | 98.46/97.23 |
| 2–4 m | 6811/6851 | 6762/6787 | 99.42/99.63 | 95.62/94.44 |
| 4–8 m | 7832/7834 | 7781/7782 | 99.97/99.99 | 93.78/93.09 |
| ≥8 m | 4217/4217 | 4178/4178 | 100.00/100.00 | 87.10/86.19 |
| Unknown | 0/27 | 0/21 | 0.00/0.00 | 48.52/42.59 |

Thresholds are unchanged: M=10, entropy>0.2, next raw max-sigmoid confidence>0.4, XY distance<2m. Top10 is selected by ego attention within the head's confidence-preselected 50 queries. Sources with entropy<=0.2 are retained in CSVs but do not count as actually selected-for-matching queries. Current-frame detections have no extra >0.4 selection gate. Pseudo detection classes and GT IDs do not constrain either model matching strategy.

NN uses the original independent nearest candidate, allowing many-to-one. Hungarian uses the identical input set and distance matrix, forbidden edges at >=2m, K unmatched columns of cost2m and free unused detections. Model matches are computed before independent GT evaluation.

GT associations reuse the project's class-consistent confidence-ordered greedy <2m identity protocol, num_lidar_pts>0 and class ranges. Current queries use native decoded top300, next queries use all >0.4 pseudo candidates. Multiple eligible same-class GT centers within the identity gate make identity ambiguous and unverifiable. Precision=correct/reliably evaluable outputs; coverage=accepted matches/all actual entropy-triggered Top10 query-frames; matchable coverage=matchable sources with any accepted match/all reliably identified persistent sources with a corresponding high-confidence pseudo detection. Matchable coverage does not itself require correct identity. Unverifiable matches are reported separately, not counted as correct.

Separation is the next-frame true source identity's GT center distance to the nearest *other* valid GT center, not the prediction-to-pseudo residual. Unknown identities/separations remain in overall results and the Unknown CSV bin. Bins are fixed at [0,2),[2,4),[4,8),[8,infinity]. Bootstrap uses 10,000 whole-scene draws, seed20261106 and shared resamples for paired comparisons. Sparse/degenerate precision CIs are omitted. Full denominators and CI columns are in the CSVs.

Native timestamp and boundary behavior are preserved, including the existing `data_next.timestamp` still holding the current timestamp; nothing is silently corrected. 480 native batches and all frame NN decisions were checked against the original loss. 30821 GT identity/center associations were verified against original human annotation tables.

## Saved-pickle consistency audit

The saved run used sequential batch1; diagnostics use independent scene slots in batch8. The audit aligns predicted detections with predicted detections by class and one-to-one center distance, without GT. It quantifies replay differences; it does not assert bit-identical outputs or recover attention from GT.

- Compared Top10 query-frames: 37270.
- Same predicted class associations: 37266.
- Median / 95th percentile detection-center difference: 0.006922 / 0.154151 m.
- Centers within 0.1m: 92.26%.
- Median / 95th percentile best-motion first-point difference: 0.007833 / 0.189070 m.
- Motion mode agreement: 97.76%.

See `reference_pkl_replay_crosscheck.csv/json` for the full descriptive audit. Matching statistics in the plot refer to the diagnostic replay, not to exact hidden queries of the batch1 pickle.

## Files and reproduction

`figures/matching_quality_robustness.pdf/png` are the vector PDF and 400DPI PNG; fonts are actual embedded Times New Roman. `per_pair_matching_results.csv` includes unmatched, entropy-gated and boundary rows; filter `scope=real_next_frame` and `selected_for_matching=True` for primary denominators. `matching_quality_summary.csv`, `matching_robustness_by_distance.csv` and `paired_scene_bootstrap_differences.csv` supply the plotted real numbers. `identity_gate_1m_*` changes only offline identity verification.

Reproduce with `bash run_analysis.sh`, then run `compare_reference_pkl.py` and `publish_results.py` in the sparsedrive environment with PYTHONDONTWRITEBYTECODE=1. The complete historical OEL analysis was archived at `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/reviewer_case_study/matching_analysis/archives/oel_before_v3_20261106_232235`. Original source, checkpoint and reference pickle checksums are in `original_inputs_manifest.json` and verified in `validation_results.json`.
