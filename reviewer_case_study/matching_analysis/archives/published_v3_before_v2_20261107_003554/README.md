# Current figure: Stage2 v3 diagnostic replay

The canonical `figures/matching_quality_robustness.png/pdf` has been updated for the latest real Stage2-v3 result. [Current report](runs/stage2_v3_20261106_232235/README.md), [current summary CSV](runs/stage2_v3_20261106_232235/matching_quality_summary.csv), [current distance CSV](runs/stage2_v3_20261106_232235/matching_robustness_by_distance.csv).

This is the pretrained v3 checkpoint, whose recorded training split includes these evaluation samples; it is not an independent OEL-AD robustness result. The reference pickle lacks matching intermediates, so additional native diagnostic replay was required. See `figures/matching_quality_robustness_source.json` for provenance and replay checks.

Historical root CSVs, scripts and `artifact_manifest.json` still describe the earlier OEL checkpoint. Their complete unchanged copy, including the old figures and artifact manifest, is in [oel_before_v3_20261106_232235](archives/oel_before_v3_20261106_232235/README.md). Verify the historical manifest against that archived directory. Run the current script in `runs/stage2_v3_20261106_232235` to reproduce the current figure; the historical root `run_analysis.sh` reproduces the earlier OEL run.

---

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
