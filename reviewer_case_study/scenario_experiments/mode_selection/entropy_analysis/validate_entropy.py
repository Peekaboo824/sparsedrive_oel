#!/usr/bin/env python
"""Independently verify restored entropy, matching, correlations and subgroup sizes."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_entropy import OUT,MODE,SCENARIO,CASE,METHODS,CATEGORIES,readcsv,digest
sys.path.insert(0,str(CASE))
from analyze import PATHS


def truth(x):return x is True or x=='True'


def check_close(a,b,tolerance=1e-9):
    assert abs(float(a)-float(b))<tolerance,(a,b)


def subset_rows(rows,subset):
    if subset=='all_frames':return rows
    if subset=='common_three_models_no_zero':return [r for r in rows if truth(r['common_three_models_no_zero_scores'])]
    if subset=='certified_no_active_detection':return [r for r in rows if truth(r['raw_entropy_equals_post_certified_no_active_detection'])]
    raise ValueError(subset)


def main():
    for p in OUT.glob('*.py'):compile(p.read_text(),str(p),'exec')
    data=dict(np.load(MODE/'aligned_mode_outputs.npz'));restored=dict(np.load(OUT/'entropy_probabilities.npz'))
    tokens=data['sample_tokens'].tolist();ix={t:j for j,t in enumerate(tokens)};n=len(tokens);assert n==3159
    assert np.array_equal(restored['sample_tokens'],data['sample_tokens'])
    # Reproduce the project formula through torch logit + softmax, independently
    # of the odds-normalization path used by analyze_entropy.py.
    score=torch.tensor(data['post_rescore_scores'],dtype=torch.float64)
    probabilities=torch.softmax(torch.logit(score),dim=-1)
    expected=(-(probabilities*torch.log(probabilities+1e-9)).sum(-1)).clamp_min(0).numpy()
    assert np.isfinite(expected).all() and (expected>=0).all() and (expected<=np.log(6)+1e-8).all()
    assert np.allclose(restored['post_entropy_nat'],expected,atol=1e-12)
    assert np.allclose(restored['post_softmax_probabilities'],probabilities.numpy(),atol=1e-12)
    assert np.allclose(restored['post_softmax_probabilities'].sum(-1),1,atol=1e-12)
    rows=readcsv(OUT/'per_frame_entropy_selection.csv');assert len(rows)==9477
    by={(r['method'],r['sample_token']):r for r in rows};assert len(by)==len(rows)
    mode={(r['method'],r['sample_token']):r for r in readcsv(MODE/'per_frame_mode_metrics.csv')}
    support={(r['method'],r['sample_token']):r for r in readcsv(MODE/'per_frame_rescore_support.csv')}
    labels={r['sample_token']:r for r in readcsv(SCENARIO/'scenario_labels.csv')}
    nozero=(data['post_rescore_scores']>0).all(-1);common=nozero.all(0);assert common.sum()==2475
    inactive=np.zeros((3,n),bool)
    for mi,m in enumerate(METHODS):
        for j,t in enumerate(tokens):
            r=by[(m,t)];original=mode[(m,t)]
            assert r['scenario']==labels[t]['scenario'] and r['scene_token']==labels[t]['scene_token']
            check_close(r['post_entropy_nat'],expected[mi,j]);check_close(r['post_entropy_normalized'],expected[mi,j]/np.log(6))
            for key in ['selection_regret_m','selected_Avg_L2_m','oracle_Avg_L2_m','oracle_hit_pct']:check_close(r[key],original[key])
            assert int(r['selected_mode'])==int(original['selected_mode'])
            assert truth(r['common_three_models_no_zero_scores'])==common[j]
            assert truth(r['all_scores_strictly_invertible'])==nozero[mi,j]
            inactive[mi,j]=float(support[(m,t)]['max_prequality_detection_confidence'])<.5
            assert truth(r['raw_entropy_equals_post_certified_no_active_detection'])==inactive[mi,j]
            if inactive[mi,j]:check_close(r['certified_raw_entropy_nat'],expected[mi,j]);assert nozero[mi,j]
            else:assert r['certified_raw_entropy_nat']==''
    assert np.array_equal(inactive,restored['certified_no_active_detection'])
    summaries=readcsv(OUT/'entropy_selection_by_scenario.csv')
    for s in summaries:
        rr=subset_rows([r for r in rows if r['method']==s['method'] and (s['scenario']=='All' or r['scenario']==s['scenario'])],s['subset'])
        assert len(rr)==int(s['n_frames'])
        h=np.array([float(r['post_entropy_nat']) for r in rr]);reg=np.array([float(r['selection_regret_m']) for r in rr]);hit=np.array([float(r['oracle_hit_pct']) for r in rr])
        check_close(h.mean(),s['mean_post_entropy_nat']);check_close(reg.mean(),s['mean_regret_m']);check_close(hit.mean(),s['oracle_hit_pct'])
        if len(rr)>=3 and h.std()>1e-14 and reg.std()>1e-14:check_close(spearmanr(h,reg)[0],s['rho_entropy_vs_regret'])
        if len(rr)>=3 and h.std()>1e-14 and hit.std()>1e-14:check_close(spearmanr(h,hit)[0],s['rho_entropy_vs_oracle_hit'])
    bins=readcsv(OUT/'entropy_quintiles.csv')
    for s in summaries:
        if s['subset']=='certified_no_active_detection':continue
        rr=[r for r in bins if r['subset']==s['subset'] and r['scenario']==s['scenario'] and r['method']==s['method']]
        assert sum(int(r['n_frames']) for r in rr)==int(s['n_frames'])
        for key,summarykey in [('mean_regret_m','mean_regret_m'),('oracle_hit_pct','oracle_hit_pct')]:
            check_close(sum(float(r[key])*int(r['n_frames']) for r in rr)/int(s['n_frames']),s[summarykey])
    fixed=readcsv(OUT/'entropy_threshold_0p2.csv')
    for s in fixed:
        rr=subset_rows([r for r in rows if r['method']==s['method'] and (s['scenario']=='All' or r['scenario']==s['scenario'])],s['subset'])
        rr=[r for r in rr if (float(r['post_entropy_nat'])<=.2)==(s['entropy_group']=='H_le_0p2')]
        assert len(rr)==int(s['n_frames'])
        if rr:check_close(np.mean([float(r['selection_regret_m']) for r in rr]),s['mean_regret_m'])
    pairs=readcsv(OUT/'paired_entropy_changes.csv');assert len(pairs)==6318
    seen=set()
    for r in pairs:
        t=r['sample_token'];baseline=r['baseline'];key=(baseline,t);assert key not in seen;seen.add(key)
        b=by[(baseline,t)];o=by[('oel',t)]
        check_close(float(b['post_entropy_nat'])-float(o['post_entropy_nat']),r['entropy_reduction_nat'])
        check_close(float(b['selection_regret_m'])-float(o['selection_regret_m']),r['regret_reduction_m'])
        check_close(float(b['selected_Avg_L2_m'])-float(o['selected_Avg_L2_m']),r['selected_L2_gain_m'])
        assert truth(r['both_raw_entropy_certified'])==(inactive[METHODS.index(baseline),ix[t]] and inactive[2,ix[t]])
    pairsummary=readcsv(OUT/'paired_entropy_changes_by_scenario.csv')
    for s in pairsummary:
        rr=[r for r in pairs if r['baseline']==s['baseline'] and (s['scenario']=='All' or r['scenario']==s['scenario'])]
        if s['subset']=='common_three_models_no_zero':rr=[r for r in rr if common[ix[r['sample_token']]]]
        elif s['subset']=='baseline_zero_score':rr=[r for r in rr if int(by[(r['baseline'],r['sample_token'])]['n_zero_score_modes'])>0]
        elif s['subset']=='both_raw_entropy_certified':rr=[r for r in rr if inactive[METHODS.index(r['baseline']),ix[r['sample_token']]] and inactive[2,ix[r['sample_token']]]]
        else:assert s['subset']=='all_frames'
        assert len(rr)==int(s['n_identical_frame_pairs'])
        x=np.array([float(r['entropy_reduction_nat']) for r in rr]);y=np.array([float(r['regret_reduction_m']) for r in rr])
        check_close(x.mean(),s['mean_entropy_reduction_nat']);check_close(y.mean(),s['mean_regret_reduction_m'])
        if len(rr)>=3 and x.std()>1e-14 and y.std()>1e-14:check_close(spearmanr(x,y)[0],s['rho_entropy_reduction_vs_regret_reduction'])
    rawpair=next(r for r in pairsummary if r['scenario']=='All' and r['subset']=='both_raw_entropy_certified' and r['baseline']=='planning_only')
    assert int(rawpair['n_identical_frame_pairs'])==2076
    lowP=next(r for r in fixed if r['subset']=='all_frames' and r['scenario']=='All' and r['method']=='planning_only' and r['entropy_group']=='H_le_0p2')
    assert int(lowP['n_frames'])==59
    lowrows=[r for r in rows if r['method']=='planning_only' and float(r['post_entropy_nat'])<=.2]
    assert sum(float(r['oracle_hit_pct'])==100 for r in lowrows)==1
    assert all(int(r['n_zero_score_modes'])>0 for r in lowrows)
    protocol=json.loads((OUT/'protocol.json').read_text())
    for p,h in protocol['source_hashes'].items():assert digest(Path(p))==h
    previous=json.loads((MODE/'protocol.json').read_text())
    for m,p in PATHS.items():assert previous['original_results_signature'][m]=={'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
    figures=['entropy_regret_selection_quintiles','entropy_selection_correlations','paired_entropy_change_vs_regret','entropy_distribution_and_sensitivity']
    for stem in figures:
        with Image.open(OUT/'figures'/(stem+'.png')) as im:im.verify()
        assert (OUT/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF')
    assert (OUT/'summary.md').stat().st_size>8000
    result={'status':'passed','n_valid_tokens':n,'n_model_frame_entropies_verified':len(rows),'n_paired_model_changes_verified':len(pairs),
            'independent_torch_logit_softmax_reconstruction_matches':True,'same_regret_and_selection_as_original_analysis':True,
            'common_three_models_no_zero_frames':int(common.sum()),'paired_certified_raw_entropy_frames_PO_vs_OEL':2076,
            'no_unidentified_pre_rescore_entropies_fabricated':True,'all_subgroup_counts_and_correlations_recomputed':True,
            'n_figure_pairs_verified':len(figures),'original_result_stats_and_recorded_source_hashes_unchanged':True}
    (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
