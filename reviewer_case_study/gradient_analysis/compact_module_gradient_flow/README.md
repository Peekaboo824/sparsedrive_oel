# Compact module gradient flow

Uses the original 3 training pairs (8 native Evo matches), not full-validation statistics. This is a parameter-gradient figure; the Shared agent feature row names the parameter block that produces shared Agent/Ego features. It is not an activation-gradient row.

Within each pair, combine squared parameter norms and shared inner products before calculating the module norm or cosine. Average these pair-level quantities across 3 pairs. Fine-module cosine values are never directly averaged to obtain merged-module cosine.

The frozen anchors and unused depth branch have no gradient for either objective and are excluded from the five displayed modules. Detection head is shown separately, not labelled as all Perception heads. Other absent paths retain None / N/A.

Map head is omitted from this view; full module scope and sampling details are retained here and in protocol_and_validation.json. Its values remain in omitted_module_summary.csv and all_modules_summary.csv. The prior combined Perception heads figure is retained in previous_perception_heads/. Positive means do not establish positive alignment for every training pair or for the entire model.

All module labels and cell annotations use regular black text, without a highlighted row border. Norm colors use LogNorm(0.1,100); cosine uses [-1,1]. Evo gradients are raw, before the update weight 0.5.

The figure uses one combined title, with no separate (a)/(b) headings, sample-count banner or explanatory footer. Those protocol details remain in this README and JSON.

Module membership, per-pair sufficient statistics and summary values are saved in the CSVs. The original input files, original module_gradient_flow figures and draw_fig.py remain unchanged.

Reproduce with the project Python environment:

`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/gradient_analysis/compact_module_gradient_flow/plot.py`

Outputs: `../figures/module_gradient_flow_compact.pdf` and `.png`.
