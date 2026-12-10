# Current figure: Stage2 v2 diagnostic replay

The canonical `figures/matching_quality_robustness.png/pdf` has been updated for the latest real Stage2-v2 result. [Current report](runs/stage2_v2_20261107_003554/README.md), [current summary CSV](runs/stage2_v2_20261107_003554/matching_quality_summary.csv), [current distance CSV](runs/stage2_v2_20261107_003554/matching_robustness_by_distance.csv).

The canonical figure now uses the visual constants from `draw_entropy_performance_conditional_shift10_demo_12x6.py`: a 12 × 6 inch canvas, Times New Roman, 28/24/20 pt titles/labels/ticks, 2.5 pt black frames and bar borders, 2.0 pt ticks, 2.8 pt curves, and a light-gray dotted grid. The PNG is 4800 × 2400 pixels at 400 DPI; the PDF is vector output with embedded TrueType fonts. The measured v2 values and precomputed confidence intervals are unchanged. Sample counts remain in the tables and embedded data; they are omitted from the axis ticks to avoid overlap at the larger font size.

For this updated style, run the [standalone plotting script](../../draw_matching_quality_robustness_standalone_12x6.py) from the project environment:

```bash
python draw_matching_quality_robustness_standalone_12x6.py
```

It embeds all plotted counts and confidence intervals directly and requires only NumPy and Matplotlib; it does not load CSVs, a checkpoint, or a results pickle. Paths are resolved relative to the script, so it also runs from another working directory. Use `--output-dir /path/to/output` for a separate destination. Project font files are registered automatically; `--font-dir` can supply Times New Roman when copying the script elsewhere. Only visual parameters are reused from the entropy demo, never its demonstration data or coordinate shifts. Earlier renderings are preserved in `figures/style_backups/`. The run-directory figures preserve the original small-canvas style.

This is the pretrained v2 checkpoint. Its recorded Stage2 training split has zero sample/scene overlap with the current test set; this is not the OEL-AD adapted checkpoint. The reference pickle lacks matching intermediates, so additional native diagnostic replay was required. See `figures/matching_quality_robustness_source.json` for provenance and replay checks.

Historical root CSVs, scripts and `artifact_manifest.json` still describe the earlier OEL checkpoint. Their complete unchanged copy, including the old figures and artifact manifest, is in [oel_before_v3_20261106_232235](archives/oel_before_v3_20261106_232235/README.md). Verify the historical manifest against that archived directory. The scripts in `runs/stage2_v2_20261107_003554` reproduce the original v2 analysis and small-canvas plot; the historical root `run_analysis.sh` reproduces the earlier OEL run.

---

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
