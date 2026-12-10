# Stage2 v2 matching quality and robustness

This figure is measured diagnostic output for **Stage2 v2**, not the previous OEL-AD adapted checkpoint and not the synthetic illustration.

Reference pickle: `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/work_dirs/stage2_v2/eval_boston_20261107_003408_123132_CST/run/results.pkl`

Checkpoint: `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/ckpt/nuscenes_boston_sg_split_v2/sparsedrive_stage2.pth`

The reference pickle omits attention weights, raw query identities and the detached copied-head detections required by `get_evo_loss()`. This run therefore applies the original matching code to additional frozen eval-mode FP16 inference of the same checkpoint and test configuration. It is a companion diagnostic replay, not direct extraction of missing tensors from the saved pickle. No adaptation or optimizer update is performed.

The Boston custom evaluation has 94 scenes / 3,727 frames. The primary matching cohort contains 3,633 real adjacent pairs; 94 scene-terminal self-copies are separately reported. The checkpoint's recorded Stage2 training annotations overlap this evaluation in 0 samples and 0 scenes. This establishes disjointness from the recorded Stage2 split only; earlier pretraining overlap has not been established. The evaluated model is the v2 pretrained checkpoint, not an OEL-AD adapted checkpoint.

## Measured results

| Metric | Nearest Neighbor | Hungarian |
| --- | --- | --- |
| Matching precision (%) | 99.3608 | 99.7281 |
| Overall matching coverage (%) | 55.4060 | 50.5175 |
| Matchable-agent coverage (%) | 95.6081 | 94.5077 |
| Duplicate target rate (%) | 8.4321 | 0.0000 |
| Empty-match rate (%) | 2.3672 | 2.3672 |
| Correct / evaluable | 9638 / 9700 | 9538 / 9564 |
| Unverifiable output matches | 10429 | 8789 |
| Output matches / selected queries | 20129 / 36330 | 18353 / 36330 |
| Triggered real-next frames | 3633 | 3633 |
| Duplicate detections / unique used detections | 1530 / 18145 | 0 / 18353 |

| Separation | NN correct/evaluable | H correct/evaluable | Precision % NN/H | Coverage % NN/H |
| --- | --- | --- | --- | --- |
| 0–2 m | 372/381 | 368/374 | 97.64/98.40 | 85.38/81.06 |
| 2–4 m | 3821/3869 | 3784/3802 | 98.76/99.53 | 85.49/82.89 |
| 4–8 m | 3884/3886 | 3845/3846 | 99.95/99.97 | 82.52/81.26 |
| ≥8 m | 1561/1561 | 1541/1541 | 100.00/100.00 | 70.64/69.41 |
| Unknown | 0/3 | 0/1 | 0.00/0.00 | 41.01/34.48 |

Thresholds are unchanged: M=10, entropy>0.2, next raw max-sigmoid confidence>0.4, XY distance<2m. Top10 is selected by ego attention within the head's confidence-preselected 50 queries. Sources with entropy<=0.2 are retained in CSVs but do not count as actually selected-for-matching queries. Current-frame detections have no extra >0.4 selection gate. Pseudo detection classes and GT IDs do not constrain either model matching strategy.

NN uses the original independent nearest candidate, allowing many-to-one. Hungarian uses the identical input set and distance matrix, forbidden edges at >=2m, K unmatched columns of cost2m and free unused detections. Model matches are computed before independent GT evaluation.

GT associations reuse the project's class-consistent confidence-ordered greedy <2m identity protocol, num_lidar_pts>0 and class ranges. Current queries use native decoded top300, next queries use all >0.4 pseudo candidates. Multiple eligible same-class GT centers within the identity gate make identity ambiguous and unverifiable. Precision=correct/reliably evaluable outputs; coverage=accepted matches/all actual entropy-triggered Top10 query-frames; matchable coverage=matchable sources with any accepted match/all reliably identified persistent sources with a corresponding high-confidence pseudo detection. Matchable coverage does not itself require correct identity. Unverifiable matches are reported separately, not counted as correct.

Separation is the next-frame true source identity's GT center distance to the nearest *other* valid GT center, not the prediction-to-pseudo residual. Unknown identities/separations remain in overall results and the Unknown CSV bin. Bins are fixed at [0,2),[2,4),[4,8),[8,infinity]. Bootstrap uses 10,000 whole-scene draws, seed20261106 and shared resamples for paired comparisons. Sparse/degenerate precision CIs are omitted. Full denominators and CI columns are in the CSVs.

Native timestamp and boundary behavior are preserved, including the existing `data_next.timestamp` still holding the current timestamp; nothing is silently corrected. 480 native batches and all frame NN decisions were checked against the original loss. 18072 GT identity/center associations were verified against original human annotation tables.

The previous v3 run remains unchanged at `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/reviewer_case_study/matching_analysis/runs/stage2_v3_20261106_232235`; its previously published figures were backed up at `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/reviewer_case_study/matching_analysis/archives/published_v3_before_v2_20261107_003554`.

## Saved-pickle consistency audit

The saved run used sequential batch1; diagnostics use independent scene slots in batch8. The audit aligns predicted detections with predicted detections by class and one-to-one center distance, without GT. It quantifies replay differences; it does not assert bit-identical outputs or recover attention from GT.

- Compared Top10 query-frames: 37270.
- Same predicted class associations: 37239.
- Median / 95th percentile detection-center difference: 0.020333 / 0.300176 m.
- Centers within 0.1m: 83.76%.
- Median / 95th percentile best-motion first-point difference: 0.024280 / 0.451317 m.
- Motion mode agreement: 92.43%.

See `reference_pkl_replay_crosscheck.csv/json` for the full descriptive audit. Matching statistics in the plot refer to the diagnostic replay, not to exact hidden queries of the batch1 pickle.

## Files and reproduction

`figures/matching_quality_robustness.pdf/png` are the vector PDF and 400DPI PNG; fonts are actual embedded Times New Roman. `per_pair_matching_results.csv` includes unmatched, entropy-gated and boundary rows; filter `scope=real_next_frame` and `selected_for_matching=True` for primary denominators. `matching_quality_summary.csv`, `matching_robustness_by_distance.csv` and `paired_scene_bootstrap_differences.csv` supply the plotted real numbers. `identity_gate_1m_*` changes only offline identity verification.

Reproduce with `bash run_analysis.sh`, then run `compare_reference_pkl.py` and `publish_results.py` in the sparsedrive environment with PYTHONDONTWRITEBYTECODE=1. The complete historical OEL analysis was archived at `/vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code/reviewer_case_study/matching_analysis/archives/oel_before_v3_20261106_232235`. Original source, checkpoint and reference pickle checksums are in `original_inputs_manifest.json` and verified in `validation_results.json`.
