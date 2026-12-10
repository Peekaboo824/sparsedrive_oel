#!/usr/bin/env python
"""Independent metric recomputation and original-output/source integrity checks."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_modes import OUT,SCENARIO,CASE,ROOT,METHODS,CATEGORIES,readcsv,digest
sys.path.insert(0,str(CASE))
from analyze import load,PATHS


def main():
    for path in OUT.glob('*.py'):compile(path.read_text(),str(path),'exec')
    data=dict(np.load(OUT/'aligned_mode_outputs.npz'))
    n=len(data['sample_tokens']);assert n==3159
    tokens=data['sample_tokens'].tolist();ix={t:j for j,t in enumerate(tokens)}
    labels={r['sample_token']:r for r in readcsv(SCENARIO/'scenario_labels.csv')}
    planning={r['sample_token']:r for r in readcsv(SCENARIO/'per_frame_planning.csv')}
    assert set(tokens)==set(labels)==set(planning)
    infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];info={i['token']:i for i in infos}
    for j,t in enumerate(tokens):
        assert np.array_equal(data['GT'][j],info[t]['gt_ego_fut_trajs'].cumsum(0))
        assert data['commands'][j]==info[t]['gt_ego_fut_cmd'].argmax()
        assert data['scenarios'][j]==labels[t]['scenario'] and data['scenes'][j]==labels[t]['scene_token']
    # An independently written, explicit timestep-weight form of the native avg.
    weights=np.array([11/36,11/36,5/36,5/36,1/18,1/18],dtype=np.float64)
    errors=np.sum(np.linalg.norm(data['planning'].astype(np.float64)-data['GT'][None,:,None],axis=-1)*weights,axis=-1)
    assert np.allclose(errors,data['errors'],atol=1e-6,rtol=1e-6)
    choices=data['selected'];scores=data['post_rescore_scores'];assert np.array_equal(choices,scores.argmax(-1))
    measured=data['errors'];selected=np.take_along_axis(measured,choices[...,None],axis=2)[...,0];oracle=measured.min(2);regret=selected-oracle
    assert (regret>=-1e-9).all()
    frame=readcsv(OUT/'per_frame_mode_metrics.csv');assert len(frame)==3*n
    byframe={(r['method'],r['sample_token']):r for r in frame};assert len(byframe)==len(frame)
    for mi,m in enumerate(METHODS):
        for j,t in enumerate(tokens):
            r=byframe[(m,t)];assert int(r['selected_mode'])==choices[mi,j]
            for key,value in [('selected_Avg_L2_m',selected[mi,j]),('oracle_Avg_L2_m',oracle[mi,j]),('selection_regret_m',regret[mi,j])]:assert abs(float(r[key])-value)<1e-9
            assert abs(selected[mi,j]-float(planning[t][m+'_Avg_L2_m']))<1e-6
            assert float(r['oracle_hit_pct'])==100.*(regret[mi,j]<=1e-6)
            e=measured[mi,j];s=scores[mi,j];credits=[]
            for a in range(6):
                for b in range(a+1,6):
                    if abs(e[a]-e[b])<=1e-6:continue
                    credits.append(.5 if s[a]==s[b] else float((s[a]-s[b])*(e[a]-e[b])<0))
            if credits:assert abs(np.mean(credits)*100-float(r['pairwise_score_order_accuracy_pct']))<1e-9
    candidates=readcsv(OUT/'per_candidate_metrics.csv');assert len(candidates)==3*n*6
    seen=set()
    for r in candidates:
        mi=METHODS.index(r['method']);j=ix[r['sample_token']];k=int(r['mode']);key=(mi,j,k);assert key not in seen;seen.add(key)
        assert abs(float(r['Avg_L2_m'])-measured[mi,j,k])<1e-9
        assert abs(float(r['post_rescore_sigmoid_score'])-float(scores[mi,j,k]))<1e-12
    grouped=readcsv(OUT/'mode_metrics_by_scenario.csv');assert len(grouped)==12
    for r in grouped:
        mi=METHODS.index(r['method']);mask=np.ones(n,bool) if r['scenario']=='All' else data['scenarios']==r['scenario']
        assert mask.sum()==int(r['n_frames'])
        for key,arr in [('selected_Avg_L2_m',selected),('oracle_Avg_L2_m',oracle),('selection_regret_m',regret)]:assert abs(arr[mi,mask].mean()-float(r[key]))<1e-9
    interventions=readcsv(OUT/'mode_index_interventions_by_scenario.csv');assert len(interventions)==36
    for r in interventions:
        a=METHODS.index(r['candidate_model']);b=METHODS.index(r['mode_index_from_model']);mask=np.ones(n,bool) if r['scenario']=='All' else data['scenarios']==r['scenario']
        values=measured[a,np.arange(n),choices[b]]
        assert abs(values[mask].mean()-float(r['counterfactual_Avg_L2_m']))<1e-9
    decomposed=readcsv(OUT/'planning_gain_decomposition_by_scenario.csv');assert len(decomposed)==8
    for r in decomposed:
        assert abs(float(r['selected_L2_gain_m'])-float(r['oracle_candidate_gain_m'])-float(r['selection_regret_reduction_m']))<1e-9
        assert abs(float(r['selected_L2_gain_m'])-float(r['fixed_candidates_selection_swap_gain_m'])-float(r['fixed_mode_trajectory_swap_gain_m']))<1e-9
    support=readcsv(OUT/'per_frame_rescore_support.csv');assert len(support)==len(frame)
    for r in support:
        assert (float(r['max_prequality_detection_confidence'])<.5)==(int(r['saved_detections_at_rescore_threshold'])==0)
        assert float(r['has_zero_score_mode_pct'])==float(byframe[(r['method'],r['sample_token'])]['has_zero_score_mode_pct'])
        if float(r['max_prequality_detection_confidence'])<.5:assert float(r['has_zero_score_mode_pct'])==0
    support_summary=readcsv(OUT/'rescore_support_by_scenario.csv');assert len(support_summary)==12
    for r in support_summary:
        rr=[a for a in support if a['method']==r['method'] and (r['scenario']=='All' or a['scenario']==r['scenario'])]
        for key in ['no_detection_above_rescore_threshold_pct','has_zero_score_mode_pct','oracle_score_is_zero_pct']:assert abs(np.mean([float(a[key]) for a in rr])-float(r[key]))<1e-9
    sub=readcsv(OUT/'zero_score_subgroups.csv')
    for r in decomposed:
        rr=[x for x in sub if x['scenario']==r['scenario'] and x['baseline']==r['baseline']]
        assert sum(int(x['n_frames']) for x in rr)==int(r['n_frames'])
        assert abs(sum(float(x['weighted_contribution_to_all_frames_mean_gain_m']) for x in rr)-float(r['selected_L2_gain_m']))<1e-9
    col=readcsv(OUT/'zero_score_oracle_GT_collision_per_frame.csv');assert len(col)==sum(float(r['oracle_score_is_zero_pct'])>0 for r in frame)
    assert len(col)==367
    for r in col:
        assert float(r['oracle_saved_score'])==0
        assert float(byframe[(r['method'],r['sample_token'])]['oracle_score_is_zero_pct'])==100
    # Independently recheck 12 oracle collisions directly with the unchanged full-box native function.
    sys.path.insert(0,str(SCENARIO))
    from evaluate_planning import Config,build_dataset,PlanningMetric
    import torch
    cfg=Config.fromfile(str(CASE/'native_runtime/native_visualize_config.py'));dataset=build_dataset(cfg.data.val.eval_config)
    dsi={i['token']:j for j,i in enumerate(dataset.data_infos)};native=PlanningMetric()
    for r in col[::max(1,len(col)//12)][:12]:
        t=r['sample_token'];mi=METHODS.index(r['method']);j=ix[t];k=int(r['oracle_mode'])
        futures=[torch.tensor(np.asarray(b).copy(),dtype=torch.float64).unsqueeze(0) for b in dataset.get_ann_info(dsi[t])['fut_boxes']]
        flags=native.evaluate_single_coll(torch.tensor(data['planning'][mi,j,k]),futures).numpy().astype(bool)
        gt=np.array([int(float(planning[t]['GT_collision_'+q])) for q in ['0p5','1p0','1p5','2p0','2p5','3p0']],bool)
        flags &= ~gt
        assert float(flags.any())*100==float(r['oracle_any_GT_box_collision_pct'])
        assert abs(np.mean([flags[:k].mean() for k in [2,4,6]])*100-float(r['oracle_Avg_GT_box_collision_pct']))<1e-8
    protocol=json.loads((OUT/'protocol.json').read_text())
    for path,h in protocol['source_hashes'].items():assert digest(Path(path))==h
    for m,path in PATHS.items():
        assert protocol['original_results_signature'][m]=={'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    anchors=json.loads((OUT/'anchor_alignment.json').read_text());assert anchors['all_three_fixed_anchor_arrays_identical']
    assert len({anchors[m]['anchor_bytes_sha256'] for m in METHODS})==1
    for m in METHODS:
        path=Path(anchors[m]['checkpoint']);assert [path.stat().st_size,path.stat().st_mtime_ns]==[anchors[m]['checkpoint_bytes'],anchors[m]['checkpoint_mtime_ns']]
    figures=['candidate_quality_and_regret','mode_selection_quality','planning_gain_decomposition','mode_index_interventions','rescore_support']
    for name in figures:
        with Image.open(OUT/'figures'/(name+'.png')) as im:im.verify()
        assert (OUT/'figures'/(name+'.pdf')).read_bytes().startswith(b'%PDF')
    assert (OUT/'summary.md').stat().st_size>8000
    result={'status':'passed','n_GT_valid_frames':n,'n_method_frame_records':len(frame),'n_candidate_errors_verified':len(candidates),
            'n_road_groups_including_All':4,'original_final_trajectory_error_matches_main_table':True,
            'actual_mode_matches_saved_argmax_for_all_frames':True,'three_checkpoint_fixed_anchors_identical':True,
            'n_mode_index_swap_group_means_verified':len(interventions),'n_zero_score_oracle_collision_checks':len(col),
            'n_independent_unfiltered_native_collision_rechecks':12,'n_figures_verified':len(figures),
            'original_result_and_checkpoint_stats_unchanged':True,'original_decoder_source_unchanged':True}
    (OUT/'validation_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
