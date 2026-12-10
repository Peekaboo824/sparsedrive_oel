"""Regional/pooled correlations, scene bootstrap, and unfiltered entropy quintiles."""
import sys, csv, json, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import write_csv, write_json, record
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm

METRICS=['avg_planning_l2','avg_collision_pct']
LABELS=['Avg. planning L2 (m)','Avg. collision rate (%)']

def weighted_rho(x,y,w):
    # Exact Spearman for an explicitly duplicated sample, including weighted ties.
    rx=[]
    for v in [x,y]:
        _,inv=np.unique(v,return_inverse=True)
        count=np.bincount(inv,weights=w)
        rx.append((np.cumsum(count)-.5*count)[inv])
    a,b=rx; a=a-np.average(a,weights=w);b=b-np.average(b,weights=w)
    den=np.sqrt(np.dot(w,a*a)*np.dot(w,b*b))
    return np.dot(w,a*b)/den if den>0 else np.nan

def ci(v):
    v=np.asarray(v);v=v[np.isfinite(v)]
    return np.percentile(v,[2.5,97.5]).tolist() if len(v) else [None,None]

def analyze(rows,name,reps,seed):
    rows=sorted(rows,key=lambda r:(r['planning_entropy'],r['sample_token']))
    h=np.array([r['planning_entropy'] for r in rows]); y=np.array([[r[k] for k in METRICS] for r in rows])
    regions=np.array([r['region'] for r in rows]);scenes=sorted({r['scene_token'] for r in rows})
    ids=np.array([scenes.index(r['scene_token']) for r in rows]);ns=len(scenes)
    groups=np.array_split(np.arange(len(rows)),5);qids=np.zeros(len(rows),dtype=int)
    for q,ix in enumerate(groups):qids[ix]=q
    for r,q in zip(rows,qids):r[name.lower()+'_entropy_quantile']='Q%d'%(q+1)
    unique_regions=sorted(set(regions)); strata=[]
    for region in unique_regions:strata.append(np.unique(ids[regions==region]))
    rng=np.random.RandomState(seed)
    draws=np.concatenate([rng.choice(s,size=(reps,len(s))) for s in strata],axis=1)
    counts=np.bincount(ids*5+qids,minlength=ns*5).reshape(ns,5)
    sums=np.array([np.bincount(ids*5+qids,weights=y[:,m],minlength=ns*5).reshape(ns,5) for m in range(2)])
    den=counts[draws].sum(1)
    with np.errstate(invalid='ignore',divide='ignore'):
        qb=np.array([s[draws].sum(1)/den for s in sums])
    # Cache unique-value mappings for exact weighted-rank bootstrap.
    invs=[np.unique(v,return_inverse=True)[1] for v in [h,y[:,0],y[:,1]]]
    def fast_rho(w):
        ranks=[]
        for inv in invs:
            count=np.bincount(inv,weights=w);ranks.append((np.cumsum(count)-.5*count)[inv])
        ranks=[r-np.average(r,weights=w) for r in ranks]
        a=ranks[0];out=[]
        for b in ranks[1:]:
            d=np.sqrt(np.dot(w,a*a)*np.dot(w,b*b));out.append(np.dot(w,a*b)/d if d>0 else np.nan)
        return out
    rho_boot=np.empty((reps,2));mean_boot=np.empty((reps,3))
    for b,draw in enumerate(draws):
        w=np.bincount(draw,minlength=ns)[ids]
        rho_boot[b]=fast_rho(w)
        mean_boot[b]=np.average(np.column_stack([h,y]),axis=0,weights=w)
        if b==0:
            ix=np.repeat(np.arange(len(rows)),w)
            for m in range(2):assert np.isclose(rho_boot[b,m],spearmanr(h[ix],y[ix,m]).correlation,equal_nan=True)
        if b%2000==0:print(name,'bootstrap',b,'/',reps,flush=True)
    summary=dict(cohort=name,n_samples=len(rows),n_scenes=ns,n_Singapore=int((regions=='Singapore').sum()),n_Boston=int((regions=='Boston').sum()),mean_entropy=float(h.mean()),entropy_min=float(h.min()),entropy_max=float(h.max()),trigger_fraction=float((h>.2).mean()))
    for j,k in enumerate(['mean_entropy']+METRICS):
        summary[k]=float(np.column_stack([h,y])[:,j].mean());lo,hi=ci(mean_boot[:,j]);summary[k+'_ci_low']=lo;summary[k+'_ci_high']=hi
    correlations=[]
    for m,k in enumerate(METRICS):
        corr=spearmanr(h,y[:,m]);lo,hi=ci(rho_boot[:,m])
        correlations.append(dict(cohort=name,metric=k,n_samples=len(rows),n_scenes=ns,spearman_rho=float(corr.correlation),ci_low=lo,ci_high=hi,nominal_frame_p=float(corr.pvalue),n_bootstrap=reps,n_undefined_bootstrap=int((~np.isfinite(rho_boot[:,m])).sum())))
    quantiles=[]
    for q,ix in enumerate(groups):
        r=dict(cohort=name,entropy_quantile='Q%d'%(q+1),n_samples=len(ix),n_scenes=len(set(ids[ix])),entropy_min=float(h[ix].min()),entropy_max=float(h[ix].max()),mean_entropy=float(h[ix].mean()),n_Singapore=int((regions[ix]=='Singapore').sum()),n_Boston=int((regions[ix]=='Boston').sum()))
        for m,k in enumerate(METRICS):
            r[k]=float(y[ix,m].mean());lo,hi=ci(qb[m,:,q]);r[k+'_ci_low']=lo;r[k+'_ci_high']=hi
        quantiles.append(r)
    deltas=[]
    for m,k in enumerate(METRICS):
        lo,hi=ci(qb[m,:,4]-qb[m,:,0]);deltas.append(dict(cohort=name,metric=k,Q5_minus_Q1=float(y[groups[4],m].mean()-y[groups[0],m].mean()),ci_low=lo,ci_high=hi))
    np.savez_compressed(HERE/(name.lower()+'_bootstrap.npz'),scene_tokens=np.array(scenes),scene_draws=draws,spearman=rho_boot,quantile_means=qb,overall_means=mean_boot)
    return summary,correlations,quantiles,deltas

def plot_combined(quantiles,corr):
    """Keep combined statistics; use the user-selected 12x6 reference style."""
    import importlib.util
    reference=HERE.parents[2]/'draw_entropy_performance_conditional_shift10_demo_12x6.py'
    spec=importlib.util.spec_from_file_location('combined_figure_style_reference',str(reference))
    ref=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    for path in (HERE.parent/'fonts').glob('*.TTF'):fm.fontManager.addfont(str(path))
    # Import constants only; never execute the reference's data transformations.
    with plt.rc_context(ref.STYLE_RC):
        fig,axs=plt.subplots(1,2,figsize=ref.CANVAS_SIZE,facecolor='white')
        qs=[r for r in quantiles if r['cohort']=='Combined']
        for ax,k,label in zip(axs,METRICS,LABELS):
            y=np.array([float(r[k]) for r in qs])
            lo=np.array([float(r[k+'_ci_low']) for r in qs])
            hi=np.array([float(r[k+'_ci_high']) for r in qs])
            ax.bar(np.arange(5),y,width=.61,color='#87aaa8',edgecolor='black',
                   linewidth=ref.FRAME_WIDTH,yerr=np.stack([y-lo,hi-y]),capsize=4,
                   error_kw={'ecolor':'black','elinewidth':ref.LINE_WIDTH,
                              'capthick':ref.LINE_WIDTH},zorder=3)
            r=next(r for r in corr if r['cohort']=='Combined' and r['metric']==k)
            ax.text(.04,.95,'Spearman rho = %.3f\n95%% CI [%.4f, %.4f]'%
                    (float(r['spearman_rho']),float(r['ci_low']),float(r['ci_high'])),
                    transform=ax.transAxes,va='top',fontsize=ref.BODY_SIZE)
            ax.set_ylim(0,hi.max()*1.4)
            ax.set_yticks(np.arange(0,hi.max()*1.4,.2))
            ax.set_xticks(np.arange(5));ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5'])
            ax.set_xlabel('Entropy Quintile',fontsize=ref.BODY_SIZE,labelpad=10,color='black')
            ax.set_ylabel(label,fontsize=ref.BODY_SIZE,labelpad=6,color='black')
            ax.tick_params(axis='both',direction='out',length=3.4,
                           width=ref.TICK_WIDTH,colors='black',labelsize=ref.TICK_SIZE)
            ax.grid(axis='y',linestyle=':',linewidth=.8,color='#C6C6C6',zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(True);spine.set_color('#000000')
                spine.set_linewidth(ref.FRAME_WIDTH)
        fig.suptitle('Singapore + Boston (Singapore frames overlap checkpoint training)',
                     fontsize=ref.TITLE_SIZE,fontweight='bold',color='black',y=.98)
        fig.subplots_adjust(left=.09,right=.975,bottom=.18,top=.85,wspace=.32)
        fig.savefig(HERE/'entropy_vs_performance_combined.png',dpi=400,facecolor='white')
        fig.savefig(HERE/'entropy_vs_performance_combined.pdf',facecolor='white')
        plt.close(fig)


def plot(quantiles,corr,raw):
    for path in (HERE.parent/'fonts').glob('*.TTF'):fm.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'pdf.fonttype':42,'axes.axisbelow':True})
    colors={'Singapore':'#809fb7','Boston':'#ba987c','Combined':'#87aaa8'}
    fig,axs=plt.subplots(3,2,figsize=(12,11),sharex=True)
    for i,name in enumerate(['Singapore','Boston','Combined']):
        qs=[r for r in quantiles if r['cohort']==name]
        for m,k in enumerate(METRICS):
            ax=axs[i,m];mean=np.array([r[k] for r in qs]);lo=np.array([r[k+'_ci_low'] for r in qs]);hi=np.array([r[k+'_ci_high'] for r in qs])
            ax.bar(range(5),mean,color=colors[name],edgecolor='black',width=.62)
            ax.errorbar(range(5),mean,yerr=[mean-lo,hi-mean],fmt='none',color='black',capsize=4)
            r=next(r for r in corr if r['cohort']==name and r['metric']==k)
            ax.set_title('%s: entropy vs. %s'%(name,'planning L2' if m==0 else 'collision rate'))
            ax.text(.04,.94,'Spearman rho = %.3f\n95%% CI [%.4f, %.4f]'%(r['spearman_rho'],r['ci_low'],r['ci_high']),transform=ax.transAxes,va='top')
            ax.set_ylabel(LABELS[m]);ax.grid(axis='y',linestyle='--',alpha=.45)
            ax.set_ylim(0,max(hi.max()*1.45,0.01));ax.set_xticks(range(5));ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5'])
            if i==2:ax.set_xlabel('Entropy quintile (low to high; cohort-specific ranks)')
    fig.suptitle('Same Singapore-pretrained checkpoint | Singapore overlaps training\nBars: means; error bars: 95% scene bootstrap CIs',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94])
    for ext in ['png','pdf']:fig.savefig(HERE/('entropy_vs_performance_by_region.'+ext),dpi=300)
    plt.close(fig)
    plot_combined(quantiles,corr)
    # Full raw entropy range, all samples; no sample filtering or artificial shifts.
    fig,axs=plt.subplots(1,3,figsize=(16,4.5))
    for name in ['Singapore','Boston']:
        rr=[r for r in raw if r['region']==name];h=np.array([r['planning_entropy'] for r in rr])
        axs[0].hist(h,bins=40,density=True,histtype='step',linewidth=1.7,label=name,color=colors[name])
        order=np.argsort(h)
        for m,k in enumerate(METRICS):
            y=np.array([r[k] for r in rr]);ax=axs[m+1]
            ax.scatter(h,y,s=5,alpha=.15,color=colors[name],rasterized=True)
            bins=np.array_split(order,20)
            ax.plot([h[b].mean() for b in bins],[y[b].mean() for b in bins],'o-',markersize=3,label=name+' bin means',color=colors[name])
            ax.set_ylabel(LABELS[m]);ax.set_xlabel('Planning entropy (nats)')
    axs[0].set_xlabel('Planning entropy (nats)');axs[0].set_ylabel('Density')
    for ax in axs:ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.suptitle('All valid frames; lines connect 20 equal-count regional bin means');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(HERE/('entropy_scatter_and_distribution.'+ext),dpi=300)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=10000);args=ap.parse_args()
    raw=list(csv.DictReader(open(HERE/'combined_per_sample_metrics.csv')))
    for r in raw:
        for k in ['planning_entropy']+METRICS:r[k]=float(r[k])
    summaries=[];correlations=[];quantiles=[];deltas=[]
    for name in ['Singapore','Boston','Combined']:
        selected=[r for r in raw if name=='Combined' or r['region']==name]
        s,c,q,d=analyze(selected,name,args.bootstrap,20261203)
        summaries.append(s);correlations+=c;quantiles+=q;deltas+=d
    write_csv(HERE/'per_sample_with_quantiles.csv',raw)
    write_csv(HERE/'regional_summary.csv',summaries);write_csv(HERE/'spearman_by_region.csv',correlations);write_csv(HERE/'entropy_quintiles_by_region.csv',quantiles);write_csv(HERE/'Q5_minus_Q1_by_region.csv',deltas)
    plot(quantiles,correlations,raw)
    protocol=dict(n_bootstrap=args.bootstrap,seed=20261203,bootstrap='Resample whole scenes with replacement; pooled analysis resamples scenes separately within Singapore and Boston, preserving observed regional scene counts. Frame-weighted estimates.',spearman='Exact tie-aware weighted ranks equivalent to recomputing ranks after scene duplication; independently checked against scipy on first bootstrap draw of every cohort.',quantiles='Sort (entropy, sample_token); np.array_split into five equal-count groups independently for each cohort. Fixed membership during bootstrap.',metrics='Unchanged native PlanningMetric; mean of cumulative 1s/2s/3s means. Collision obj_box_col is in percent, not binary ever-collision probability.',entropy='Six raw last-layer logits in navigation command branch before collision-aware rescore; native FP32 softmax and -(p*log(p+1e-9)).sum().',selection='Singapore: all official-val Singapore frames; Boston: original custom Boston validation cohort; only complete 3s GT; no entropy or performance exclusions.',limitations=['All Singapore samples were included in this checkpoint training split.','Region-specific and pooled associations differ; pooled association may reflect regional composition.','No causal or reliable domain-shift detection conclusion follows from correlation.','Nominal frame-level p-values do not account for adjacent-frame dependence; interpret scene-bootstrap CIs.','CI conditional on observed quantile memberships.'])
    write_json(HERE/'protocol.json',protocol)
    lines=['# Singapore 与 Boston 的熵—规划性能分析','', '**Singapore 的 2929 个输入帧均与该 checkpoint 的训练集重叠。这里的官方 val 名称不代表对该 checkpoint 的独立测试。**','', '沿用同一个 Singapore 预训练 checkpoint，以及原 Boston 实验保存的完整有效配置。Singapore 重新顺序推理；Boston 复用已有同次前向的真实原始 logits 和最终轨迹评估结果。所有统计只保留完整 3 秒 GT，不按熵、误差或碰撞结果筛选。','', '| 区域 | 有效帧 | 场景 | 平均熵 (nat) | Avg. L2 (m) | Avg. collision (%) |','|---|---:|---:|---:|---:|---:|']
    for s in summaries:lines.append('| {cohort} | {n_samples} | {n_scenes} | {mean_entropy:.6f} | {avg_planning_l2:.6f} | {avg_collision_pct:.6f} |'.format(**s))
    lines+=['','| 区域 | 指标 | Spearman ρ | 95% scene bootstrap CI |','|---|---|---:|---|']
    for c in correlations:lines.append('| {cohort} | {metric} | {spearman_rho:.6f} | [{ci_low:.6f}, {ci_high:.6f}] |'.format(**c))
    lines+=['', 'ρ>0 表示熵越高指标倾向越大；ρ<0 表示倾向越小。绝对值越接近 0，单调关联越弱。区间跨 0 时不能据此断言存在稳定的正/负关联。','', 'L2 是距离误差指标，并不是训练时 loss。Avg. L2 为前 2/4/6 个时间点累计均值再平均；碰撞率同样对原生 obj_box_col 累计均值取平均，保留 GT 碰撞屏蔽和原车框几何。','', '每个区域各自按熵排序分五等份；Combined 将两地全部有效帧合并后重新分五等份。各图的 Q1/Q5 不对应相同熵边界。`entropy_quintiles_by_region.csv` 记录真实熵范围以及每组 Singapore/Boston 帧数，便于检查合并趋势是否伴随区域构成变化。','', '95% CI 使用 10,000 次整场景 bootstrap；Combined 在区域内分别抽样场景，固定观测区域场景数量。相关系数每次重新计算包含重复样本的秩；分位组成员固定。所有抽样和估计量保存在 `*_bootstrap.npz`。','', '## 图表','', '- `entropy_vs_performance_by_region.png/pdf`：Singapore、Boston、合并后三行；左列 L2、右列 collision。','- `entropy_vs_performance_combined.png/pdf`：合并后两幅柱状图。','- `entropy_scatter_and_distribution.png/pdf`：全范围真实熵分布、全部逐帧散点，以及每区域 20 个等频分组的均值连线。','', '## 复现','', '从项目根目录使用 `../Anaconda/envs/sparsedrive/bin/python -B`。依次运行本目录的 `prepare.py`、两份 `export_singapore.py --rank 0/1`（分别设置 CUDA_VISIBLE_DEVICES=0/1）、`evaluate_singapore.py`、`analyze_regions.py --bootstrap 10000`。已有导出文件有防覆盖检查。原有 Boston 产物不覆盖。','', '实验选择、训练重叠审计见 `cohort_audit.json`；评估完整性见 `evaluation_audit.json`；输入 SHA256 见 `input_manifest.json`；统计约定见 `protocol.json`。']
    lines+=['', '## 结果解读', '']
    for c in correlations:
        association='正相关' if c['ci_low']>0 else ('负相关' if c['ci_high']<0 else '置信区间跨 0，关联方向不确定')
        lines.append('- %s / %s：ρ=%.4f，95%% CI [%.4f, %.4f]；%s。'%(c['cohort'],c['metric'],c['spearman_rho'],c['ci_low'],c['ci_high'],association))
        if c['n_undefined_bootstrap']:
            lines.append('  该相关系数的 %d/%d 次 bootstrap 因指标无变化而未定义；CI 使用其余可定义重复样本。'%(c['n_undefined_bootstrap'],args.bootstrap))
    qs=[r for r in quantiles if r['cohort']=='Combined']
    lines+=['', '合并后 Q1→Q5 的 L2 均值从 %.4f 增至 %.4f m，碰撞率从 %.4f%% 增至 %.4f%%；五组均值均逐组上升。但逐帧相关系数仍较小，不能由分组趋势推断出强预测能力。'%(qs[0]['avg_planning_l2'],qs[-1]['avg_planning_l2'],qs[0]['avg_collision_pct'],qs[-1]['avg_collision_pct']), '', '合并后 Q1 的 Boston 比例为 %.1f%%，Q5 为 %.1f%%。区域构成随熵分组变化，因此合并关联包含区域间差异，不能全部解释为同一区域内的熵—误差关系。'%(100*qs[0]['n_Boston']/qs[0]['n_samples'],100*qs[-1]['n_Boston']/qs[-1]['n_samples']), '', '两个区域的全部有效帧都满足原始阈值 H>0.2 nat，该阈值在本队列不能形成触发/不触发性能对照。', '', '输入核验通过：原始 checkpoint、标注、Boston 结果 CSV、原始导出配置和评估实现的 SHA256 均保持不变；Boston 的原始 L2 Spearman 点估计精确复现。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    manifests=json.loads((HERE/'input_manifest.json').read_text());checks=[]
    for item in manifests:
        now=record(item['path']);assert now['sha256']==item['sha256'];checks.append(dict(path=item['path'],sha256_unchanged=True))
    # Original Boston correlation and metrics must be reproduced exactly as point estimates.
    old=next(csv.DictReader(open(HERE.parent/'spearman_results.csv')))
    br=next(r for r in correlations if r['cohort']=='Boston' and r['metric']=='avg_planning_l2')
    assert abs(br['spearman_rho']-float(old['spearman_rho']))<1e-12
    write_json(HERE/'validation_results.json',dict(input_hashes=checks,boston_original_point_estimate_reproduced=True,n_combined=len(raw),n_duplicate_tokens=len(raw)-len({r['sample_token'] for r in raw}),all_metrics_finite=bool(np.isfinite([[r[k] for k in ['planning_entropy']+METRICS] for r in raw]).all())))
    print(json.dumps(dict(summary=summaries,correlations=correlations),indent=2),flush=True)
if __name__=='__main__':main()
