"""Publish checked v2 figure at the requested canonical path, with provenance.

Historical root CSVs and model/result files are preserved. New statistics remain
inside this run directory, and the canonical figure has an explicit source file.
"""
import ast
import hashlib
import json
import re
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def fmt(value,n=2):
    return f'{value:.{n}f}' if np.isfinite(value) else 'N/A'


def table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
        + ['| '+' | '.join(map(str,row))+' |' for row in rows])


def main():
    plan=json.loads((OUT/'protocol.json').read_text())
    validation=json.loads((OUT/'validation_results.json').read_text())
    assert validation['status']=='passed'
    cross=json.loads((OUT/'reference_pkl_replay_crosscheck.json').read_text())
    summary=pd.read_csv(OUT/'matching_quality_summary.csv').set_index('strategy')
    robust=pd.read_csv(OUT/'matching_robustness_by_distance.csv').set_index(['strategy','separation_bin'])
    frame=pd.read_csv(OUT/'per_frame_matching_results.csv')
    methods=['Nearest Neighbor','Hungarian']
    nn,hu=(summary.loc[m] for m in methods)
    quality=[]
    for label,key in [('Matching precision (%)','precision_pct'),('Overall matching coverage (%)','coverage_pct'),
        ('Matchable-agent coverage (%)','matchable_coverage_pct'),('Duplicate target rate (%)','duplicate_rate_pct'),
        ('Empty-match rate (%)','empty_match_rate_pct')]:
        quality.append([label,fmt(nn[key],4),fmt(hu[key],4)])
    quality.extend([['Correct / evaluable',f'{int(nn.correct_count)} / {int(nn.evaluable_count)}',f'{int(hu.correct_count)} / {int(hu.evaluable_count)}'],
        ['Unverifiable output matches',int(nn.unverifiable_count),int(hu.unverifiable_count)],
        ['Output matches / selected queries',f'{int(nn.matched_count)} / {int(nn.selected_count)}',f'{int(hu.matched_count)} / {int(hu.selected_count)}'],
        ['Triggered real-next frames',int(nn.triggered_frames),int(hu.triggered_frames)],
        ['Duplicate detections / unique used detections',f'{int(nn.duplicate_detection_count)} / {int(nn.unique_matched_detection_count)}',f'{int(hu.duplicate_detection_count)} / {int(hu.unique_matched_detection_count)}']])
    distance=[]
    for label in ['0–2 m','2–4 m','4–8 m','≥8 m','Unknown']:
        a,b=(robust.loc[(m,label)] for m in methods)
        distance.append([label,f'{int(a.correct_count)}/{int(a.evaluable_count)}',f'{int(b.correct_count)}/{int(b.evaluable_count)}',
            f'{fmt(a.precision_pct)}/{fmt(b.precision_pct)}',f'{fmt(a.coverage_pct)}/{fmt(b.coverage_pct)}'])
    image=Image.open(OUT/'figures/matching_quality_robustness.png')
    assert image.size==(2880,1220)
    assert all(abs(x-400)<.01 for x in image.info['dpi'])
    pdf=(OUT/'figures/matching_quality_robustness.pdf').read_bytes()
    assert b'/FontFile2' in pdf and b'/Subtype /Image' not in pdf
    names={x.decode() for x in re.findall(rb'/BaseFont /([^\s/<]+)',pdf)}
    assert names and all('TimesNewRoman' in name for name in names)
    for path in OUT.glob('*.py'):
        ast.parse(path.read_text())
    # Check current original inputs again immediately before publishing.
    originals=json.loads((OUT/'original_inputs_manifest.json').read_text())
    for name,record in originals.items():
        p=Path(name)
        assert p.stat().st_size==record['bytes'] and p.stat().st_mtime_ns==record['mtime_ns'],name
    quality_text=table(['Metric','Nearest Neighbor','Hungarian'],quality)
    distance_text=table(['Separation','NN correct/evaluable','H correct/evaluable','Precision % NN/H','Coverage % NN/H'],distance)
    note=f'''# Stage2 v2 matching quality and robustness

This figure is measured diagnostic output for **Stage2 v2**, not the previous OEL-AD adapted checkpoint and not the synthetic illustration.

Reference pickle: `{plan['reference_results_pkl']}`

Checkpoint: `{plan['checkpoints']['v2']}`

The reference pickle omits attention weights, raw query identities and the detached copied-head detections required by `get_evo_loss()`. This run therefore applies the original matching code to additional frozen eval-mode FP16 inference of the same checkpoint and test configuration. It is a companion diagnostic replay, not direct extraction of missing tensors from the saved pickle. No adaptation or optimizer update is performed.

The Boston custom evaluation has 94 scenes / 3,727 frames. The primary matching cohort contains 3,633 real adjacent pairs; 94 scene-terminal self-copies are separately reported. The checkpoint's recorded Stage2 training annotations overlap this evaluation in 0 samples and 0 scenes. This establishes disjointness from the recorded Stage2 split only; earlier pretraining overlap has not been established. The evaluated model is the v2 pretrained checkpoint, not an OEL-AD adapted checkpoint.

## Measured results

{quality_text}

{distance_text}

Thresholds are unchanged: M=10, entropy>0.2, next raw max-sigmoid confidence>0.4, XY distance<2m. Top10 is selected by ego attention within the head's confidence-preselected 50 queries. Sources with entropy<=0.2 are retained in CSVs but do not count as actually selected-for-matching queries. Current-frame detections have no extra >0.4 selection gate. Pseudo detection classes and GT IDs do not constrain either model matching strategy.

NN uses the original independent nearest candidate, allowing many-to-one. Hungarian uses the identical input set and distance matrix, forbidden edges at >=2m, K unmatched columns of cost2m and free unused detections. Model matches are computed before independent GT evaluation.

GT associations reuse the project's class-consistent confidence-ordered greedy <2m identity protocol, num_lidar_pts>0 and class ranges. Current queries use native decoded top300, next queries use all >0.4 pseudo candidates. Multiple eligible same-class GT centers within the identity gate make identity ambiguous and unverifiable. Precision=correct/reliably evaluable outputs; coverage=accepted matches/all actual entropy-triggered Top10 query-frames; matchable coverage=matchable sources with any accepted match/all reliably identified persistent sources with a corresponding high-confidence pseudo detection. Matchable coverage does not itself require correct identity. Unverifiable matches are reported separately, not counted as correct.

Separation is the next-frame true source identity's GT center distance to the nearest *other* valid GT center, not the prediction-to-pseudo residual. Unknown identities/separations remain in overall results and the Unknown CSV bin. Bins are fixed at [0,2),[2,4),[4,8),[8,infinity]. Bootstrap uses 10,000 whole-scene draws, seed20261106 and shared resamples for paired comparisons. Sparse/degenerate precision CIs are omitted. Full denominators and CI columns are in the CSVs.

Native timestamp and boundary behavior are preserved, including the existing `data_next.timestamp` still holding the current timestamp; nothing is silently corrected. {validation['native_batches_checked']} native batches and all frame NN decisions were checked against the original loss. {validation['human_GT_identity_center_checks']} GT identity/center associations were verified against original human annotation tables.

The previous v3 run remains unchanged at `{plan['previous_v3_run']}`; its previously published figures were backed up at `{plan['previous_published_v3_backup']}`.

## Saved-pickle consistency audit

The saved run used sequential batch1; diagnostics use independent scene slots in batch8. The audit aligns predicted detections with predicted detections by class and one-to-one center distance, without GT. It quantifies replay differences; it does not assert bit-identical outputs or recover attention from GT.

- Compared Top10 query-frames: {cross['compared_top10_queries']}.
- Same predicted class associations: {cross['same_class_associations']}.
- Median / 95th percentile detection-center difference: {cross['detector_center_error_median_m']:.6f} / {cross['detector_center_error_p95_m']:.6f} m.
- Centers within 0.1m: {cross['detector_center_within_0p1m_pct']:.2f}%.
- Median / 95th percentile best-motion first-point difference: {cross['first_motion_point_error_median_m']:.6f} / {cross['first_motion_point_error_p95_m']:.6f} m.
- Motion mode agreement: {cross['motion_mode_agreement_pct']:.2f}%.

See `reference_pkl_replay_crosscheck.csv/json` for the full descriptive audit. Matching statistics in the plot refer to the diagnostic replay, not to exact hidden queries of the batch1 pickle.

## Files and reproduction

`figures/matching_quality_robustness.pdf/png` are the vector PDF and 400DPI PNG; fonts are actual embedded Times New Roman. `per_pair_matching_results.csv` includes unmatched, entropy-gated and boundary rows; filter `scope=real_next_frame` and `selected_for_matching=True` for primary denominators. `matching_quality_summary.csv`, `matching_robustness_by_distance.csv` and `paired_scene_bootstrap_differences.csv` supply the plotted real numbers. `identity_gate_1m_*` changes only offline identity verification.

Reproduce with `bash run_analysis.sh`, then run `compare_reference_pkl.py` and `publish_results.py` in the sparsedrive environment with PYTHONDONTWRITEBYTECODE=1. The complete historical OEL analysis was archived at `{plan['historical_archive']}`. Original source, checkpoint and reference pickle checksums are in `original_inputs_manifest.json` and verified in `validation_results.json`.
'''
    (OUT/'README.md').write_text(note)
    provenance=dict(data_kind='MEASURED_STAGE2_V2_NATIVE_DIAGNOSTIC_REPLAY',
        source_run=str(OUT),reference_pickle=plan['reference_results_pkl'],checkpoint=plan['checkpoints']['v2'],
        statistics_csv=str(OUT/'matching_quality_summary.csv'),robustness_csv=str(OUT/'matching_robustness_by_distance.csv'),
        historical_OEL_archive=plan['historical_archive'],previous_v3_run=plan['previous_v3_run'],previous_published_v3_backup=plan['previous_published_v3_backup'],training_overlap_samples=0,
        direct_pickle_hidden_tensor_extraction=False,GT_used_only_for_offline_identity_evaluation=True,
        original_reference_pickle_unchanged=True,png_pixels=list(image.size),png_dpi=list(image.info['dpi']))
    for extension in ['png','pdf']:
        source=OUT/'figures'/('matching_quality_robustness.'+extension)
        target=BASE/'figures'/source.name
        temporary=target.with_name(target.name+'.tmp')
        shutil.copy2(source,temporary)
        temporary.replace(target)
        assert sha(target)==sha(source)
    (OUT/'publication_provenance.json').write_text(json.dumps(provenance,indent=2))
    (BASE/'figures/matching_quality_robustness_source.json').write_text(json.dumps(provenance,indent=2))
    figure_meta=json.loads((OUT/'figure_metadata.json').read_text())
    figure_meta.update(provenance)
    (BASE/'figure_metadata.json').write_text(json.dumps(figure_meta,indent=2))
    notice=f'''# Current figure: Stage2 v2 diagnostic replay

The canonical `figures/matching_quality_robustness.png/pdf` has been updated for the latest real Stage2-v2 result. [Current report]({OUT.relative_to(BASE)}/README.md), [current summary CSV]({OUT.relative_to(BASE)}/matching_quality_summary.csv), [current distance CSV]({OUT.relative_to(BASE)}/matching_robustness_by_distance.csv).

This is the pretrained v2 checkpoint. Its recorded Stage2 training split has zero sample/scene overlap with the current test set; this is not the OEL-AD adapted checkpoint. The reference pickle lacks matching intermediates, so additional native diagnostic replay was required. See `figures/matching_quality_robustness_source.json` for provenance and replay checks.

Historical root CSVs, scripts and `artifact_manifest.json` still describe the earlier OEL checkpoint. Their complete unchanged copy, including the old figures and artifact manifest, is in [{Path(plan['historical_archive']).name}]({Path(plan['historical_archive']).relative_to(BASE)}/README.md). Verify the historical manifest against that archived directory. Run the current script in `{OUT.relative_to(BASE)}` to reproduce the current figure; the historical root `run_analysis.sh` reproduces the earlier OEL run.

---

'''
    (BASE/'README.md').write_text(notice+quality_text+'\n\n'+distance_text+'\n')
    records={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*'))
        if p.is_file() and not any(part.startswith('.') for part in p.relative_to(OUT).parts)
        and p.name!='artifact_manifest.json' and p.suffix!='.log'}
    (OUT/'artifact_manifest.json').write_text(json.dumps(records,indent=2))
    print(quality_text,flush=True)
    print('Published real v2 figure:',BASE/'figures/matching_quality_robustness.png',flush=True)


if __name__=='__main__':
    main()
