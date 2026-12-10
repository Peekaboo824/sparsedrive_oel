#!/usr/bin/env python
"""Audit rescore support from original pre-quality detection scores, read-only."""
import csv
import gc
import json
import sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
CASE=OUT.parent.parent
ROOT=CASE.parent
sys.path.insert(0,str(CASE))
sys.path.insert(0,str(OUT))
sys.dont_write_bytecode=True
from analyze import load,PATHS
from analyze_modes import METHODS,CATEGORIES,readcsv,writecsv,digest


def main():
    mode_rows=readcsv(OUT/'per_frame_mode_metrics.csv')
    index={(r['method'],r['sample_token']):r for r in mode_rows}
    audit={(r['method'],r['sample_token']):int(r['result_index']) for r in readcsv(CASE/'identity_audit.csv') if r['status']=='unique_pose_fingerprint'}
    arrays=dict(np.load(OUT/'aligned_mode_outputs.npz'))
    tokens=arrays['sample_tokens'].tolist()
    rows=[]
    for mi,m in enumerate(METHODS):
        print('Read original result for pre-quality detection scores:',m,flush=True)
        raw=load(PATHS[m])
        for j,t in enumerate(tokens):
            r=raw[audit[(m,t)]]['img_bbox']
            confidence=r['cls_scores'].detach().cpu().numpy()
            plan_score=r['planning_score'].detach().cpu().numpy()[arrays['commands'][j]]
            plan=r['planning'].detach().cpu().numpy()[arrays['commands'][j]]
            assert np.array_equal(plan_score,arrays['post_rescore_scores'][mi,j])
            assert np.array_equal(plan,arrays['planning'][mi,j])
            d=index[(m,t)]
            rows.append({'sample_token':t,'scene_token':d['scene_token'],'scenario':d['scenario'],'method':m,
                         'saved_detection_count':len(confidence),'max_prequality_detection_confidence':float(confidence.max()),
                         'saved_detections_at_rescore_threshold':int((confidence>=.5).sum()),
                         'no_detection_above_rescore_threshold_pct':float(confidence.max()<.5)*100,
                         'has_zero_score_mode_pct':float(d['has_zero_score_mode_pct']),
                         'oracle_score_is_zero_pct':float(d['oracle_score_is_zero_pct'])})
        del raw;gc.collect()
    writecsv('per_frame_rescore_support.csv',rows)
    summary=[]
    for cat in CATEGORIES:
        for m in METHODS:
            rr=[r for r in rows if r['method']==m and (cat=='All' or r['scenario']==cat)]
            item={'scenario':cat,'method':m,'n_frames':len(rr)}
            for key in ['max_prequality_detection_confidence','saved_detections_at_rescore_threshold','no_detection_above_rescore_threshold_pct','has_zero_score_mode_pct','oracle_score_is_zero_pct']:
                item[key]=float(np.mean([r[key] for r in rr]))
            summary.append(item)
    writecsv('rescore_support_by_scenario.csv',summary)
    subgroup=[]
    for baseline in ['zeroshot','planning_only']:
        for cat in CATEGORIES:
            frame=[r for r in mode_rows if r['method']==baseline and (cat=='All' or r['scenario']==cat)]
            total_gain=sum(float(r['selected_Avg_L2_m'])-float(index[('oel',r['sample_token'])]['selected_Avg_L2_m']) for r in frame)
            for group in [False,True]:
                rr=[r for r in frame if (float(r['has_zero_score_mode_pct'])>0)==group]
                if not rr:continue
                gains=[float(r['selected_Avg_L2_m'])-float(index[('oel',r['sample_token'])]['selected_Avg_L2_m']) for r in rr]
                subgroup.append({'scenario':cat,'baseline':baseline,'baseline_has_zero_score_mode':group,
                                 'n_frames':len(rr),'frame_fraction_pct':100*len(rr)/len(frame),
                                 'baseline_selected_Avg_L2_m':float(np.mean([float(r['selected_Avg_L2_m']) for r in rr])),
                                 'OEL_selected_Avg_L2_m':float(np.mean([float(index[('oel',r['sample_token'])]['selected_Avg_L2_m']) for r in rr])),
                                 'mean_gain_m':float(np.mean(gains)),
                                 'weighted_contribution_to_all_frames_mean_gain_m':float(sum(gains)/len(frame)),
                                 'share_of_summed_gain_pct':100*sum(gains)/total_gain if abs(total_gain)>1e-8 else None})
    writecsv('zero_score_subgroups.csv',subgroup)
    common={t for t in tokens if all(float(index[(m,t)]['has_zero_score_mode_pct'])==0 for m in METHODS)}
    common_rows=[]
    for cat in CATEGORIES:
        for m in METHODS:
            rr=[r for r in mode_rows if r['method']==m and r['sample_token'] in common and (cat=='All' or r['scenario']==cat)]
            item={'scenario':cat,'method':m,'n_identical_common_frames':len(rr)}
            for key in ['selected_Avg_L2_m','oracle_Avg_L2_m','selection_regret_m','oracle_hit_pct','pairwise_score_order_accuracy_pct']:
                item[key]=float(np.mean([float(r[key]) for r in rr if r[key]!=''])) if rr else None
            common_rows.append(item)
    writecsv('all_methods_no_zero_score_sensitivity.csv',common_rows)
    protocol={'score_used':'Original saved cls_scores before centerness multiplication, rather than quality-weighted scores_3d. Native decoder selects top300 class scores first; these include global maximum across900 queries.',
              'rescore_detection_threshold':.5,
              'scope':'Absence of any saved top300 pre-quality score >=.5 implies no native detection query reaches rescore threshold. Number of >=.5 detections is only the saved top300 count.',
              'n_joint_no_zero_score_frames':len(common),
              'limitation':'Zero-score frame subgroups are observational and post-treatment. They are not an ablation, no-rescore rerun, or causal estimate. Raw planning logits before rescore are absent; zeros alone cannot identify every veto.',
              'detection_decoder_source_sha256':digest(ROOT/'projects/mmdet3d_plugin/models/detection3d/decoder.py')}
    (OUT/'rescore_support_protocol.json').write_text(json.dumps(protocol,indent=2))
    print('RESCORE SUPPORT COMPLETE',json.dumps([r for r in summary if r['scenario']=='All']),flush=True)


if __name__=='__main__':main()
