# Current figure: Stage2 v2 diagnostic replay

The current canonical plot uses **ordinary-project-protocol precision** in both panels: `protocol_correct_count / protocol_evaluable_count`. It retains ambiguous identity assignments made by the existing class-aware greedy GT matcher, rather than applying the extra unique-GT ambiguity exclusion used by the original plot. These assigned identities can themselves be ambiguous; this is not a definitive accuracy over all selected queries. Coverage still uses all 36,330 selected query-frames. Every selected query is accounted for below.

| Ordinary-protocol accounting | Nearest Neighbor | Hungarian |
| --- | ---: | ---: |
| Protocol-assigned correct | 10,859 | 10,711 |
| Protocol-assigned incorrect | 678 | 467 |
| Output matches lacking GT association at one or both ends | 8,592 | 7,175 |
| Unmatched selected queries | 16,201 | 17,977 |
| All selected queries | 36,330 | 36,330 |
| Ordinary-protocol precision (%) | 94.1233 | 95.8222 |
| Output identity-association availability (%) | 57.3153 | 60.9056 |
| Overall matching coverage (%) | 55.4060 | 50.5175 |

Panel (b) shows the same precision definition for the four original known-distance bins. Unknown separation is omitted from this panel for readability, but retained in the embedded data, source JSON and panel (a)'s overall precision. Existing separation assignment requires a reliable current identity and valid next-frame GT: an ordinary-protocol-evaluable pair can therefore have unknown separation. Unknown's NN/H precision is 65.9731% / 72.5436% (1,078/1,634 and 1,041/1,435). The four displayed bins therefore do not contain all of the overall-precision denominator. Unverifiable and unmatched queries remain explicitly accounted for in the table; neither is counted as correct. All plotted CIs are the existing 10,000-scene-bootstrap results for the selected metric, not reused intervals from the former precision definition. The frozen run CSVs and run-directory plots are unchanged and retain both original precision columns for reproducibility.

The canonical `figures/matching_quality_robustness.png/pdf` has been updated for the latest real Stage2-v2 result. [Current report](runs/stage2_v2_20261107_003554/README.md), [current summary CSV](runs/stage2_v2_20261107_003554/matching_quality_summary.csv), [current distance CSV](runs/stage2_v2_20261107_003554/matching_robustness_by_distance.csv).

The canonical figure uses the visual constants from `draw_entropy_performance_conditional_shift10_demo_12x6.py`: a 12 × 6 inch canvas, Times New Roman, 28/24/20 pt titles/labels/ticks, 2.5 pt black frames and bar borders, 2.0 pt ticks, 2.8 pt curves, and a light-gray dotted grid. The PNG is 4800 × 2400 pixels at 400 DPI; the PDF is vector output with embedded TrueType fonts. The overall title is omitted and the legend is centered at the top; both panels have aligned horizontal-axis labels. Sample counts remain in the tables and embedded data; they are omitted from the axis ticks to avoid overlap at the larger font size.

For this updated style, run the [standalone plotting script](../../draw_matching_quality_robustness_standalone_12x6.py) from the project environment:

```bash
python draw_matching_quality_robustness_standalone_12x6.py
```

It embeds all plotted counts and confidence intervals directly and requires only NumPy and Matplotlib; it does not load CSVs, a checkpoint, or a results pickle. Paths are resolved relative to the script, so it also runs from another working directory. Use `--output-dir /path/to/output` for a separate destination. Project font files are registered automatically; `--font-dir` can supply Times New Roman when copying the script elsewhere. Only visual parameters are reused from the entropy demo, never its demonstration data or coordinate shifts. Earlier renderings are preserved in `figures/style_backups/`. The run-directory figures preserve the original small-canvas style.

This is the pretrained v2 checkpoint. Its recorded Stage2 training split has zero sample/scene overlap with the current test set; this is not the OEL-AD adapted checkpoint. The reference pickle lacks matching intermediates, so additional native diagnostic replay was required. See `figures/matching_quality_robustness_source.json` for provenance and replay checks.

Historical root CSVs, scripts and `artifact_manifest.json` still describe the earlier OEL checkpoint. Their complete unchanged copy, including the old figures and artifact manifest, is in [oel_before_v3_20261106_232235](archives/oel_before_v3_20261106_232235/README.md). Verify the historical manifest against that archived directory. The scripts in `runs/stage2_v2_20261107_003554` reproduce the original v2 analysis and small-canvas plot; the historical root `run_analysis.sh` reproduces the earlier OEL run.

---

Two additional separate figures show duplication and empty matching using the same native v2 output set, independent of GT identity evaluation:

| Metric | Nearest Neighbor | Hungarian |
| --- | ---: | ---: |
| Duplicate match rate (%) | 8.4321 = 1,530 / 18,145 | 0 = 0 / 18,353 |
| Empty-match rate (%) | 2.3672 = 86 / 3,633 | 2.3672 = 86 / 3,633 |

Duplicate rate counts destination detections used by at least two selected sources, divided by all distinct used destination detections; detections are identified separately for each frame. It is not the proportion of duplicate-involved source pairs. Empty-match rate counts matching-triggered real-next frames with no accepted match, divided by all such triggered frames; the 94 scene-boundary self-copy frames are excluded. NN's larger duplication does not mean every duplicated association has an incorrect identity. Hungarian's zero duplication follows from its one-to-one constraint. Both strategies have the same empty-frame count in this run.

Outputs: `figures/duplicate_match_rate.png/pdf`, `figures/empty_match_rate.png/pdf`, `figures/matching_failure_rates_summary.csv`, and `figures/matching_failure_rates_source.json`. Run `python draw_matching_failure_rates_standalone_12x6.py` from the project environment to reproduce both. The [standalone script](../../draw_matching_failure_rates_standalone_12x6.py) embeds all counts and precomputed scene-bootstrap 95% CIs and reads no external experiment files. Both figures use the same 12 × 6 inch canvas and font/frame/color settings as the main plot, with 400-DPI PNG and vector PDF. The ordinary positive-rate error bars use the existing 10,000 scene-cluster bootstrap intervals; Hungarian's structurally zero duplicate-rate interval is omitted.

The following tables preserve the **former, ambiguity-excluded reliable-subset definition** for comparison; their precision is not the current canonical figure's ordinary-protocol precision.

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
