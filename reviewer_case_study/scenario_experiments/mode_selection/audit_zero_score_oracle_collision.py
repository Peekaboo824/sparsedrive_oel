#!/usr/bin/env python
"""Use native GT-box collision protocol on saved zero-score oracle candidates."""
import csv,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
SCENARIO=OUT.parent
sys.path.insert(0,str(SCENARIO))
sys.path.insert(0,str(OUT))
from analyze_modes import METHODS,CATEGORIES,readcsv,writecsv
from evaluate_planning import Collisions,CASE,ROOT,Config,build_dataset


def main():
    arrays=dict(np.load(OUT/'aligned_mode_outputs.npz'))
    indices={t:j for j,t in enumerate(arrays['sample_tokens'])}
    planning={r['sample_token']:r for r in readcsv(SCENARIO/'per_frame_planning.csv')}
    cfg=Config.fromfile(str(CASE/'native_runtime/native_visualize_config.py'))
    dataset=build_dataset(cfg.data.val.eval_config)
    dsindex={r['token']:j for j,r in enumerate(dataset.data_infos)}
    collisions=Collisions();rows=[];future_cache={}
    for r in readcsv(OUT/'per_frame_mode_metrics.csv'):
        if float(r['oracle_score_is_zero_pct'])==0:continue
        t=r['sample_token'];mi=METHODS.index(r['method']);j=indices[t];mode=int(r['oracle_mode'])
        if t not in future_cache:future_cache[t]=[np.asarray(b).copy() for b in dataset.get_ann_info(dsindex[t])['fut_boxes']]
        gt=np.array([int(float(planning[t]['GT_collision_'+k])) for k in ['0p5','1p0','1p5','2p0','2p5','3p0']],dtype=bool)
        flags=collisions.flags(arrays['planning'][mi,j,mode],future_cache[t]) & ~gt
        rows.append({'sample_token':t,'scene_token':r['scene_token'],'scenario':r['scenario'],'method':r['method'],
                     'oracle_mode':mode,'oracle_Avg_L2_m':float(r['oracle_Avg_L2_m']),
                     'oracle_saved_score':float(arrays['post_rescore_scores'][mi,j,mode]),
                     'oracle_any_GT_box_collision_pct':float(flags.any())*100,
                     'oracle_Avg_GT_box_collision_pct':float(np.mean([flags[:k].mean() for k in [2,4,6]]))*100,
                     'selected_any_GT_box_collision_pct':float(planning[t][r['method']+'_any_collision_3s_pct'])})
    writecsv('zero_score_oracle_GT_collision_per_frame.csv',rows)
    summary=[]
    for cat in CATEGORIES:
        for m in METHODS:
            rr=[r for r in rows if r['method']==m and (cat=='All' or r['scenario']==cat)]
            summary.append({'scenario':cat,'method':m,'n_zero_score_oracle_frames':len(rr),
                            'n_zero_score_oracle_frames_without_GT_box_collision':sum(r['oracle_any_GT_box_collision_pct']==0 for r in rr),
                            'zero_score_oracle_GT_collision_free_pct':float(np.mean([r['oracle_any_GT_box_collision_pct']==0 for r in rr])*100) if rr else None,
                            'mean_oracle_Avg_L2_m':float(np.mean([r['oracle_Avg_L2_m'] for r in rr])) if rr else None})
    writecsv('zero_score_oracle_GT_collision_by_scenario.csv',summary)
    protocol={'source':'Unchanged native PlanningMetric.evaluate_single_coll, get_ann_info future GT boxes, same GT-ego collision exclusion as main evaluation.',
              'n_evaluated_zero_score_oracle_candidates':len(rows),'n_unfiltered_native_equality_checks':collisions.reference_checks,
              'scope':'Retrospective diagnostic on minimum-L2 candidates with observed zero saved scores. Does not recover pre-rescore logits or prove each zero was a specific collision veto. GT collision-free is relative to the project finite-horizon sampled-box protocol, not a universal safety guarantee.'}
    (OUT/'zero_score_oracle_collision_protocol.json').write_text(json.dumps(protocol,indent=2))
    print('ZERO-SCORE ORACLE GT COLLISION AUDIT',json.dumps([r for r in summary if r['scenario']=='All']),flush=True)


if __name__=='__main__':main()
