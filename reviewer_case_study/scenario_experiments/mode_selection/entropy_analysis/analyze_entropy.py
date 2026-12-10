#!/usr/bin/env python
"""Relate recoverable planning entropy to regret/selection on identical tokens.
Scores are post-rescore sigmoid values, not raw planning logits. Only explicitly
certified inactive-rescore frames are labelled raw-entropy reconstructable.
"""
import ast,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
OUT=Path(__file__).resolve().parent
MODE=OUT.parent;SCENARIO=MODE.parent;CASE=SCENARIO.parent;ROOT=CASE.parent
sys.path.insert(0,str(MODE));sys.path.insert(0,str(CASE))
sys.dont_write_bytecode=True
from analyze_modes import METHODS,CATEGORIES,readcsv,digest,cluster_ci


def savecsv(name,rows):
    if not rows:return
    with open(OUT/name,'w') as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)


def entropy_from_scores(scores):
    scores=np.asarray(scores,dtype=np.float64)
    assert np.isfinite(scores).all() and (scores>=0).all() and (scores<1).all()
    # exp(logit(s)) = s/(1-s). Zero scores carry negligible post-logit mass.
    odds=scores/(1-scores)
    assert (odds.sum(-1)>0).all()
    probabilities=odds/odds.sum(-1,keepdims=True)
    entropy=np.maximum(0.,-(probabilities*np.log(probabilities+1e-9)).sum(-1))
    return entropy,probabilities


def rho(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<3 or np.std(x)<1e-14 or np.std(y)<1e-14:return None
    return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])


def correlation_ci(x,y,scenes,repetitions=1000):
    groups=[np.flatnonzero(np.asarray(scenes)==s) for s in sorted(set(scenes))]
    if len(groups)<2:return [None,None]
    x=np.asarray(x);y=np.asarray(y);rng=np.random.RandomState(17);values=[]
    for _ in range(repetitions):
        ids=np.concatenate([groups[k] for k in rng.randint(0,len(groups),len(groups))])
        value=rho(x[ids],y[ids])
        if value is not None:values.append(value)
    return np.percentile(values,[2.5,97.5]).tolist() if values else [None,None]


def summary(rows,subset,cat,m,bootstrap=False):
    h=np.array([r['post_entropy_nat'] for r in rows]);reg=np.array([r['selection_regret_m'] for r in rows]);hit=np.array([r['oracle_hit_pct'] for r in rows]);scenes=[r['scene_token'] for r in rows]
    row={'subset':subset,'scenario':cat,'method':m,'n_frames':len(rows),'n_scenes':len(set(scenes)),
         'mean_post_entropy_nat':float(h.mean()),'median_post_entropy_nat':float(np.median(h)),
         'p10_entropy_nat':float(np.quantile(h,.1)),'p90_entropy_nat':float(np.quantile(h,.9)),
         'mean_normalized_entropy':float(h.mean()/np.log(6)),
         'mean_regret_m':float(reg.mean()),'oracle_hit_pct':float(hit.mean()),
         'mean_selected_Avg_L2_m':float(np.mean([r['selected_Avg_L2_m'] for r in rows])),
         'entropy_at_most_0p2_nat_pct':float((h<=.2).mean()*100),
         'mean_zero_modes':float(np.mean([r['n_zero_score_modes'] for r in rows])),
         'rho_entropy_vs_regret':rho(h,reg),'rho_entropy_vs_oracle_hit':rho(h,hit),
         'rho_entropy_vs_selected_L2':rho(h,[r['selected_Avg_L2_m'] for r in rows]),
         'rho_entropy_vs_oracle_L2':rho(h,[r['oracle_Avg_L2_m'] for r in rows]),
         'rho_entropy_vs_candidate_diversity':rho(h,[r['candidate_endpoint_diversity_m'] for r in rows])}
    if bootstrap:
        row['rho_entropy_regret_scene_ci_low'],row['rho_entropy_regret_scene_ci_high']=correlation_ci(h,reg,scenes)
    return row


def main():
    data=dict(np.load(MODE/'aligned_mode_outputs.npz'))
    tokens=data['sample_tokens'].tolist();n=len(tokens);assert n==3159
    h,probabilities=entropy_from_scores(data['post_rescore_scores'])
    assert h.shape==(3,n)
    old={(r['method'],r['sample_token']):r for r in readcsv(MODE/'per_frame_mode_metrics.csv')}
    support={(r['method'],r['sample_token']):r for r in readcsv(MODE/'per_frame_rescore_support.csv')}
    nozero=(data['post_rescore_scores']>0).all(-1)
    common_nozero=nozero.all(0)
    inactive=np.stack([[float(support[(m,t)]['max_prequality_detection_confidence'])<.5 for t in tokens] for m in METHODS])
    rows=[]
    for mi,m in enumerate(METHODS):
        for j,t in enumerate(tokens):
            source=old[(m,t)]
            row={'sample_token':t,'scene_token':str(data['scenes'][j]),'scenario':str(data['scenarios'][j]),'method':m,
                 'post_entropy_nat':float(h[mi,j]),'post_entropy_normalized':float(h[mi,j]/np.log(6)),
                 'effective_mode_count':float(np.exp(h[mi,j])),
                 'top1_softmax_probability':float(probabilities[mi,j].max()),
                 'all_scores_strictly_invertible':bool(nozero[mi,j]),
                 'common_three_models_no_zero_scores':bool(common_nozero[j]),
                 'raw_entropy_equals_post_certified_no_active_detection':bool(inactive[mi,j]),
                 'certified_raw_entropy_nat':float(h[mi,j]) if inactive[mi,j] else None,
                 'n_zero_score_modes':int(source['n_zero_score_modes']),
                 'selected_mode':int(source['selected_mode']),'oracle_mode':int(source['oracle_mode']),
                 'selected_Avg_L2_m':float(source['selected_Avg_L2_m']),'oracle_Avg_L2_m':float(source['oracle_Avg_L2_m']),
                 'selection_regret_m':float(source['selection_regret_m']),'oracle_hit_pct':float(source['oracle_hit_pct']),
                 'candidate_endpoint_diversity_m':float(source['candidate_endpoint_diversity_m']),
                 'raw_max_prequality_detection_score':float(support[(m,t)]['max_prequality_detection_confidence'])}
            rows.append(row)
    savecsv('per_frame_entropy_selection.csv',rows)
    np.savez_compressed(OUT/'entropy_probabilities.npz',sample_tokens=data['sample_tokens'],methods=data['methods'],
                        post_entropy_nat=h,post_softmax_probabilities=probabilities,nozero=nozero,
                        common_nozero=common_nozero,certified_no_active_detection=inactive)
    summaries=[];bins=[];fixed=[]
    for subset in ['all_frames','common_three_models_no_zero','certified_no_active_detection']:
        for cat in CATEGORIES:
            for m in METHODS:
                rr=[r for r in rows if r['method']==m and (cat=='All' or r['scenario']==cat)
                    and (subset=='all_frames' or (r['common_three_models_no_zero_scores'] if subset=='common_three_models_no_zero' else r['raw_entropy_equals_post_certified_no_active_detection']))]
                if not rr:continue
                summaries.append(summary(rr,subset,cat,m,bootstrap=cat=='All'))
                if subset!='certified_no_active_detection':
                    values=np.array([r['post_entropy_nat'] for r in rr]);edges=np.quantile(values,np.linspace(0,1,6))
                    # Equal entropy values are never arbitrarily split into different quantile bins.
                    assigned=np.searchsorted(edges[1:-1],values,side='right')
                    for q in range(5):
                        qq=[r for r,a in zip(rr,assigned) if a==q]
                        if not qq:continue
                        item={'subset':subset,'scenario':cat,'method':m,'entropy_quintile':q+1,'n_frames':len(qq),
                              'edge_low_nat':float(edges[q]),'edge_high_nat':float(edges[q+1]),
                              'mean_entropy_nat':float(np.mean([r['post_entropy_nat'] for r in qq])),
                              'mean_regret_m':float(np.mean([r['selection_regret_m'] for r in qq])),
                              'oracle_hit_pct':float(np.mean([r['oracle_hit_pct'] for r in qq])),
                              'mean_selected_Avg_L2_m':float(np.mean([r['selected_Avg_L2_m'] for r in qq])),
                              'zero_score_frame_pct':float(np.mean([r['n_zero_score_modes']>0 for r in qq])*100)}
                        for key,outkey in [('selection_regret_m','regret'),('oracle_hit_pct','oracle_hit')]:
                            item[outkey+'_ci_low'],item[outkey+'_ci_high']=cluster_ci([r[key] for r in qq],[r['scene_token'] for r in qq])
                        bins.append(item)
                for label,mask in [('H_le_0p2',lambda r:r['post_entropy_nat']<=.2),('H_gt_0p2',lambda r:r['post_entropy_nat']>.2)]:
                    qq=[r for r in rr if mask(r)]
                    fixed.append({'subset':subset,'scenario':cat,'method':m,'entropy_group':label,'n_frames':len(qq),
                                  'oracle_hit_pct':float(np.mean([r['oracle_hit_pct'] for r in qq])) if qq else None,
                                  'mean_regret_m':float(np.mean([r['selection_regret_m'] for r in qq])) if qq else None,
                                  'mean_selected_Avg_L2_m':float(np.mean([r['selected_Avg_L2_m'] for r in qq])) if qq else None,
                                  'zero_score_frame_pct':float(np.mean([r['n_zero_score_modes']>0 for r in qq])*100) if qq else None})
                print('Entropy group:',subset,cat,m,'N=',len(rr),flush=True)
    savecsv('entropy_selection_by_scenario.csv',summaries)
    savecsv('entropy_quintiles.csv',bins);savecsv('entropy_threshold_0p2.csv',fixed)
    paired=[];pair_summary=[]
    regret=np.stack([[old[(m,t)]['selection_regret_m'] for t in tokens] for m in METHODS]).astype(float)
    selected=np.stack([[old[(m,t)]['selected_Avg_L2_m'] for t in tokens] for m in METHODS]).astype(float)
    for bi,baseline in enumerate(METHODS[:2]):
        for j,t in enumerate(tokens):
            paired.append({'sample_token':t,'scene_token':str(data['scenes'][j]),'scenario':str(data['scenarios'][j]),'baseline':baseline,
                           'entropy_reduction_nat':float(h[bi,j]-h[2,j]),
                           'regret_reduction_m':float(regret[bi,j]-regret[2,j]),
                           'selected_L2_gain_m':float(selected[bi,j]-selected[2,j]),
                           'baseline_has_zero_score':bool(not nozero[bi,j]),
                           'common_no_zero_scores':bool(common_nozero[j]),
                           'both_raw_entropy_certified':bool(inactive[bi,j] and inactive[2,j])})
        for subset in ['all_frames','common_three_models_no_zero','baseline_zero_score','both_raw_entropy_certified']:
            for cat in CATEGORIES:
                rr=[r for r in paired if r['baseline']==baseline and (cat=='All' or r['scenario']==cat)
                    and (subset=='all_frames' or (subset=='common_three_models_no_zero' and r['common_no_zero_scores']) or
                         (subset=='baseline_zero_score' and r['baseline_has_zero_score']) or (subset=='both_raw_entropy_certified' and r['both_raw_entropy_certified']))]
                if not rr:continue
                x=np.array([r['entropy_reduction_nat'] for r in rr]);y=np.array([r['regret_reduction_m'] for r in rr]);gain=np.array([r['selected_L2_gain_m'] for r in rr])
                item={'baseline':baseline,'subset':subset,'scenario':cat,'n_identical_frame_pairs':len(rr),
                      'mean_entropy_reduction_nat':float(x.mean()),'mean_regret_reduction_m':float(y.mean()),'mean_selected_L2_gain_m':float(gain.mean()),
                      'rho_entropy_reduction_vs_regret_reduction':rho(x,y),'rho_entropy_reduction_vs_planning_gain':rho(x,gain),
                      'entropy_decreases_pct':float((x>1e-6).mean()*100),
                      'regret_improves_with_entropy_increase_pct':float(((x<-1e-6)&(y>1e-6)).mean()*100),
                      'regret_improves_with_entropy_decrease_pct':float(((x>1e-6)&(y>1e-6)).mean()*100)}
                if cat=='All' and subset in ['all_frames','common_three_models_no_zero','both_raw_entropy_certified']:
                    item['rho_scene_ci_low'],item['rho_scene_ci_high']=correlation_ci(x,y,[r['scene_token'] for r in rr])
                pair_summary.append(item)
    savecsv('paired_entropy_changes.csv',paired);savecsv('paired_entropy_changes_by_scenario.csv',pair_summary)
    cases=[]
    for baseline in METHODS[:2]:
        rr=[r for r in paired if r['baseline']==baseline and old[(baseline,r['sample_token'])]['selection_regret_m'] and
            h[METHODS.index(baseline),tokens.index(r['sample_token'])]<=.2 and r['regret_reduction_m']>.5]
        rr.sort(key=lambda r:-r['regret_reduction_m']);seen=set()
        for r in rr:
            if r['scene_token'] in seen:continue
            seen.add(r['scene_token']);t=r['sample_token'];j=tokens.index(t)
            cases.append(dict(r,baseline_entropy_nat=float(h[METHODS.index(baseline),j]),OEL_entropy_nat=float(h[2,j]),
                              baseline_regret_m=float(regret[METHODS.index(baseline),j]),OEL_regret_m=float(regret[2,j])))
            if len(seen)==5:break
    savecsv('low_entropy_wrong_selection_cases.csv',cases)
    source=ROOT/'projects/mmdet3d_plugin/models/sparsedrive.py'
    protocol={'n_complete_GT_frames':n,'n_model_frame_pairs':len(rows),'road_categories':CATEGORIES,
              'original_entropy_definition':'GT-command raw planning logits -> softmax -> -sum(p * log(p + 1e-9)); threshold 0.2 nats in saved Planning-only/OEL config. Training computes it before decoder collision rescoring.',
              'observed_entropy_definition':'s=post-rescore saved sigmoid score. odds=s/(1-s), p=odds/sum(odds), H=-sum(p*log(p+1e-9)), tiny negative roundoff clamped to zero. This is softmax(logit(s)), not softmax(s) and not s/sum(s). Natural-log units, max log(6).',
              'zero_and_one_handling':'Observed zero score maps to negligible post-logit mass p=0; its pre-rescore logit cannot be recovered. Scores equal to 1 would make entropy unidentifiable and cause this analysis to stop; actual data contains none. All six scores zero would also stop; actual data contains none.',
              'raw_entropy_certification':'Only frames whose saved pre-quality maximum detection confidence is <0.5 are certified collision-rescore inactive; recovered entropy then approximates raw planning entropy up to float32 sigmoid quantization. Other no-zero frames are merely a sensitivity subset, not certified raw entropy.',
              'primary_results_scope':'Final/post-rescore entropy, not the unobserved historical training entropy. Analysis cannot directly validate entropy-gated Evo training sample selection or causal mechanism.',
              'common_no_zero_frames':int(common_nozero.sum()),'certified_no_active_detection_frames':{m:int(inactive[i].sum()) for i,m in enumerate(METHODS)},
              'entropy_regret_correlation':'Spearman computed within method, road and subset. All-road rows include 1000 scene-cluster bootstrap draws; road rows are descriptive coefficients without independent-frame significance claims.',
              'paired_comparison':'Same-token entropy change and regret/planning gain, baseline minus OEL. Positive entropy change means OEL lower entropy. No change in road classification or GT metric.',
              'quintiles':'Within each method/road/subset. Equal entropy values stay together, so bin counts can differ. Cross-model bins are not matched sets of frames.',
              'source_hashes':{str(p):digest(p) for p in [source,MODE/'aligned_mode_outputs.npz',MODE/'per_frame_mode_metrics.csv',MODE/'per_frame_rescore_support.csv',SCENARIO/'scenario_labels.csv']}}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print('ENTROPY ANALYSIS COMPLETE',flush=True)


if __name__=='__main__':main()
