"""Equal-frequency entropy groups and scene-cluster uncertainty; no model fitting."""
from common import *
import argparse
import numpy as np
from scipy.stats import spearmanr, rankdata

def rho(x,y):
    x=rankdata(x);y=rankdata(y)
    x-=x.mean();y-=y.mean()
    denom=np.sqrt((x*x).sum()*(y*y).sum())
    return float((x*y).sum()/denom) if denom>0 else np.nan

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bootstrap',type=int,default=10000)
    ap.add_argument('--seed',type=int,default=20261105)
    args=ap.parse_args()
    rows=list(csv.DictReader(open(OUT/'per_sample_metrics_unbinned.csv')))
    for r in rows:
        for k in list(r):
            if k in ['sample_token','scene_token','entropy_quantile']:continue
            if k=='whether_triggered':r[k]=r[k]=='True'
            elif k in ['dataset_index','timestamp','command']:r[k]=int(r[k])
            else:r[k]=float(r[k])
    rows.sort(key=lambda r:(r['planning_entropy'],r['sample_token']))
    n=len(rows)
    groups=np.array_split(np.arange(n),5)
    for q,indices in enumerate(groups,1):
        for j in indices:rows[j]['entropy_quantile']='Q%d'%q
    h=np.array([r['planning_entropy'] for r in rows])
    y=np.array([r['avg_planning_l2'] for r in rows])
    c=np.array([r['avg_collision'] for r in rows])
    scene=np.array([r['scene_token'] for r in rows])
    scenes=sorted(set(scene));scene_ids={s:j for j,s in enumerate(scenes)}
    ids=np.array([scene_ids[s] for s in scene])
    rng=np.random.RandomState(args.seed)
    draws=rng.randint(0,len(scenes),(args.bootstrap,len(scenes)))
    counts=np.zeros((len(scenes),5));ys=np.zeros_like(counts);cs=np.zeros_like(counts)
    for q,indices in enumerate(groups):
        counts[:,q]=np.bincount(ids[indices],minlength=len(scenes))
        ys[:,q]=np.bincount(ids[indices],weights=y[indices],minlength=len(scenes))
        cs[:,q]=np.bincount(ids[indices],weights=c[indices],minlength=len(scenes))
    den=counts[draws].sum(1)
    assert (den>0).all(), 'Some bootstrap draws have empty quantile groups'
    by=ys[draws].sum(1)/den
    bc=cs[draws].sum(1)/den
    stats=[];bounds=[]
    interpolated=np.quantile(h,np.linspace(0,1,6)).tolist()
    for q,indices in enumerate(groups):
        lo,hi=np.percentile(by[:,q],[2.5,97.5])
        clo,chi=np.percentile(bc[:,q]*100,[2.5,97.5])
        stats.append(dict(entropy_quantile='Q%d'%(q+1),n_samples=len(indices),n_scenes=len(set(scene[indices])),
                   mean_planning_entropy=float(h[indices].mean()),
                   avg_planning_l2=float(y[indices].mean()),l2_ci_low=float(lo),l2_ci_high=float(hi),
                   avg_collision=float(c[indices].mean()),avg_collision_pct=float(c[indices].mean()*100),
                   collision_pct_ci_low=float(clo),collision_pct_ci_high=float(chi)))
        bounds.append(dict(entropy_quantile='Q%d'%(q+1),rank_start_1based=int(indices[0])+1,
                   rank_end_1based=int(indices[-1])+1,observed_entropy_min=float(h[indices[0]]),
                   observed_entropy_max=float(h[indices[-1]]),first_sample_token=rows[indices[0]]['sample_token'],
                   last_sample_token=rows[indices[-1]]['sample_token'],
                   tied_with_previous_group=bool(indices[0]>0 and h[indices[0]]==h[indices[0]-1]),
                   tied_with_next_group=bool(indices[-1]<n-1 and h[indices[-1]]==h[indices[-1]+1])))
    thresholds=[]
    for label,mask in [('not_triggered_H_le_0.2',h<=.2),('triggered_H_gt_0.2',h>.2)]:
        thresholds.append(dict(group=label,threshold=0.2,n_samples=int(mask.sum()),fraction=float(mask.mean()),
                       percentage=float(mask.mean()*100),mean_planning_entropy=float(h[mask].mean()) if mask.any() else None,
                       avg_planning_l2=float(y[mask].mean()) if mask.any() else None,
                       avg_collision_pct=float(c[mask].mean()*100) if mask.any() else None))
    observed=spearmanr(h,y)
    scene_groups=[np.flatnonzero(ids==j) for j in range(len(scenes))]
    bootstrap_rho=[]
    for k,draw in enumerate(draws):
        ix=np.concatenate([scene_groups[j] for j in draw])
        bootstrap_rho.append(rho(h[ix],y[ix]))
        if k%2000==0:print('Scene Spearman bootstrap',k,'/',args.bootstrap,flush=True)
    bootstrap_rho=np.asarray(bootstrap_rho)
    assert np.isfinite(bootstrap_rho).all()
    rlo,rhi=np.percentile(bootstrap_rho,[2.5,97.5])
    corr=dict(metric='planning_entropy_vs_avg_planning_l2',spearman_rho=float(observed.correlation),
              p_value_two_sided_nominal=float(observed.pvalue),n_samples=n,n_scenes=len(scenes),
              scene_bootstrap_ci_low=float(rlo),scene_bootstrap_ci_high=float(rhi),
              n_bootstrap=args.bootstrap,seed=args.seed,
              p_value_caveat='Nominal scipy asymptotic sample-level p-value; adjacent frames are dependent. Use scene-cluster CI for inference.')
    delta=[]
    for name,values,boot,scale in [('avg_planning_l2',y,by,1),('avg_collision_pct',c,bc,100)]:
        dlo,dhi=np.percentile((boot[:,4]-boot[:,0])*scale,[2.5,97.5])
        delta.append(dict(comparison='Q5_minus_Q1',metric=name,
                     estimate=float((values[groups[4]].mean()-values[groups[0]].mean())*scale),
                     ci_low=float(dlo),ci_high=float(dhi)))
    write_csv(OUT/'per_sample_entropy.csv',rows)
    write_csv(OUT/'entropy_quantile_statistics.csv',stats)
    write_csv(OUT/'entropy_quantile_boundaries.csv',bounds)
    write_csv(OUT/'entropy_threshold_statistics.csv',thresholds)
    write_csv(OUT/'spearman_results.csv',[corr])
    write_csv(OUT/'high_vs_low_entropy.csv',delta)
    np.savez_compressed(OUT/'bootstrap_replicates.npz',spearman_rho=bootstrap_rho,
                        quantile_l2=by,quantile_collision=bc,scene_draws=draws,scene_tokens=np.array(scenes))
    protocol=dict(n_valid=n,n_scenes=len(scenes),entropy_units='nats',trigger='H > 0.2 (strict)',
                  logits='6 raw last-layer planning logits in navigation-command branch; before collision-aware rescoring; exported in native forward hook',
                  entropy='torch.softmax(scores,dim=-1); -(p*torch.log(p+1e-9)).sum(); EXACT trigger formula including epsilon and native FP32 logits',
                  quantile_rule='Sort lexicographically by (native trigger entropy, sample_token), then np.array_split into 5 consecutive groups. First N mod 5 groups get one extra sample. Equal entropy ties may cross boundaries, broken deterministically by token. No drops.',
                  n_unique_entropy=int(len(np.unique(h))),n_duplicate_entropy=int(n-len(np.unique(h))),
                  quantile_interpolated_edges=interpolated,
                  actual_boundaries=bounds,
                  bootstrap=dict(unit='whole scene',n_replicates=args.bootstrap,seed=args.seed,
                     estimator='frame-weighted means; sample all 94 scenes with replacement, retaining every frame in each sampled scene; shared draws for all metrics and groups',
                     quantiles='Fixed memberships from the observed cohort; CIs conditional on those observed bins, not re-estimated cut points',
                     interval='2.5 and 97.5 percentiles; Spearman recomputes average ranks in every draw',
                     n_empty_group_draws=int((den==0).any(1).sum()),n_degenerate_spearman_draws=0),
                  units=dict(avg_collision='fraction',avg_collision_pct='percent',avg_planning_l2='metres'),
                  causality='One target domain, no source-domain comparator. Association does not establish distribution-shift detection, causal impact of entropy, or within-frame degradation relative to source performance.',
                  source_audit=str(OUT/'evaluation_audit.json'))
    write_json(OUT/'protocol.json',protocol)
    print(json.dumps(dict(quintiles=stats,spearman=corr,thresholds=thresholds,high_vs_low=delta),indent=2),flush=True)

if __name__=='__main__':main()
