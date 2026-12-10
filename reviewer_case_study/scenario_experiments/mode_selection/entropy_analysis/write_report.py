#!/usr/bin/env python
"""Report observed entropy/regret associations with raw-logit identifiability limits."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_entropy import OUT,MODE,SCENARIO,METHODS,CATEGORIES,readcsv
NAMES={'zeroshot':'Zero-shot','planning_only':'Planning-only','oel':'OEL-AD'}


def fmt(x,n=3):
    try:return f'{float(x):.{n}f}'
    except (ValueError,TypeError):return 'N/A'


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def link_report(path,relative):
    text=path.read_text();start='<!-- ENTROPY_STUDY -->';end='<!-- END_ENTROPY_STUDY -->'
    if start in text:text=text[:text.index(start)]+text[text.index(end)+len(end):].lstrip('\n')
    heading,_,body=text.partition('\n')
    block=start+'\n**新增：Planning entropy 与 regret / selection 的关系**见[熵关联分析]('+relative+')，包含同token变化、分道路统计及后处理控制。\n'+end+'\n\n'
    path.write_text(heading+'\n\n'+block+body.lstrip('\n'))


def main():
    metrics=readcsv(OUT/'entropy_selection_by_scenario.csv');paired=readcsv(OUT/'paired_entropy_changes_by_scenario.csv')
    bins=readcsv(OUT/'entropy_quintiles.csv');fixed=readcsv(OUT/'entropy_threshold_0p2.csv')
    protocol=json.loads((OUT/'protocol.json').read_text())
    p={(r['scenario'],r['method']):r for r in metrics if r['subset']=='all_frames'}
    d={(r['scenario'],r['baseline']):r for r in paired if r['subset']=='all_frames'}
    po=d[('All','planning_only')];o=p[('All','oel')]
    common={(r['scenario'],r['method']):r for r in metrics if r['subset']=='common_three_models_no_zero'}
    rawpair=next(r for r in paired if r['baseline']=='planning_only' and r['subset']=='both_raw_entropy_certified' and r['scenario']=='All')
    q=lambda cat,m,which:next(r for r in bins if r['subset']=='all_frames' and r['scenario']==cat and r['method']==m and r['entropy_quintile']==str(which))
    allrows=[r for r in metrics if r['subset']=='all_frames']
    low=[r for r in fixed if r['subset']=='all_frames' and r['scenario']=='All' and r['entropy_group']=='H_le_0p2']
    text=['# Planning entropy 与 planning regret / selection 的实际关系','',
          '**基于原来相同3,159帧、三模型9,477条记录，按sample token对应。仍采用All、Straight、Curved、Intersection与项目Avg L2；没有改模型、候选、道路标签或原始结果。**','',
          '## 本次结果','',
          f"1. **OEL内部，较高的最终分数熵与较大的选模差距相关。** All的Spearman ρ={fmt(o['rho_entropy_vs_regret'])}，按scene聚类的95% CI=[{fmt(o['rho_entropy_regret_scene_ci_low'])}, {fmt(o['rho_entropy_regret_scene_ci_high'])}]。Straight为{fmt(p[('Straight','oel')]['rho_entropy_vs_regret'])}、Curved为{fmt(p[('Curved','oel')]['rho_entropy_vs_regret'])}，Intersection仅{fmt(p[('Intersection','oel')]['rho_entropy_vs_regret'])}。不能概括为所有道路同样成立。",'',
          f"2. **跨模型的收益不能归结为熵下降。** Planning-only→OEL平均最终分数熵为{fmt(p[('All','planning_only')]['mean_post_entropy_nat'],4)}→{fmt(o['mean_post_entropy_nat'],4)} nats，选模差距却由{fmt(p[('All','planning_only')]['mean_regret_m'])}→{fmt(o['mean_regret_m'])}m。按同一token计算的熵减少与regret减少的ρ={fmt(po['rho_entropy_reduction_vs_regret_reduction'])}，CI=[{fmt(po['rho_scene_ci_low'])}, {fmt(po['rho_scene_ci_high'])}]，方向与“降熵解释收益”不同。",'',
          f"3. **重评分能产生低熵但错误的选择。** Planning-only共有59帧最终熵≤0.2 nats，其中只有1帧选中最优候选，平均regret为1.903m；59帧均含零分候选。因此最终低熵不能直接等同于高质量或正确置信。",'',
          f"4. **控制共同样本后关系更弱。** 三模型均无零分候选的2,475帧中，OEL的ρ(H,regret)降为{fmt(common[('All','oel')]['rho_entropy_vs_regret'])}。在Planning-only/OEL两组都可确认重评分未生效的同一{rawpair['n_identical_frame_pairs']}帧，原始熵变化可近似恢复，其与regret改善的ρ={fmt(rawpair['rho_entropy_reduction_vs_regret_reduction'])}，CI=[{fmt(rawpair['rho_scene_ci_low'])}, {fmt(rawpair['rho_scene_ci_high'])}]，未显示明确关系。",'',
          '## 必须区分：项目原始entropy与可恢复的最终分数entropy','',
          '项目当前`get_evo_loss`对GT command下的六个**重评分前planning logits**计算：','',
          '```text','p = softmax(raw_logits)','H_raw = -sum(p * log(p + 1e-9))','H_raw <= 0.2 时跳过该样本Evo loss','```','',
          '保存的Planning-only/OEL配置中ENTROPY_THRESHOLD均为0.2。但results.pkl只保存GT command经碰撞重评分后的sigmoid分数`s`，没有保存原始logits。本次恢复的是：','',
          '```text','odds_i = s_i / (1 - s_i)','p_i = odds_i / sum(odds)       # 等价于 softmax(logit(s))','H_post = -sum(p_i * log(p_i + 1e-9))','```','',
          '**不能直接对sigmoid分数做softmax，也不能简单用s/sum(s)代替项目logits-softmax定义。** 熵以自然对数计，单位nats，六模式最大值为ln(6)≈1.791759。归一化熵H/ln(6)另存CSV。只对约1e-9的负舍入误差截断至0。','',
          '实际数据没有s=1或六个s全为0的情况。s=0按最终softmax中的可忽略质量处理，不能反推其重评分前logit；所以不能用这些帧的H_post重建训练期的H_raw。大量模式被置零、仅剩一个模式时，H_post可接近0，即使剩下的轨迹与GT偏离很大。','',
          '额外利用原始输出的pre-quality检测最大分类置信度：若该帧所有query均小于rescore阈值0.5，则原生碰撞重评分没有可用目标，H_post可近似恢复该帧H_raw，精度受float32 sigmoid量化影响。Zero-shot满足此条件的帧为0，Planning-only为2,086，OEL为3,146；不同模型这三个集合不能直接当作相同样本比较。上述2,076帧的配对结果使用两组集合的交集。无零分候选的子集只是观测敏感性分析，不一概认定为已恢复原始熵。','',
          '本次没有重跑训练或推理，因此不能据此断言训练时Evo具体选择了哪些帧，也不能把训练门控前后的变化当作因果效应。以下主结果均明确标为H_post。','',
          '## 分道路、分模型的关系','',
          '正ρ(H,regret)表示熵越高，选模损失通常越大；负ρ(H,hit)表示熵越高，越不容易选中GT最佳候选。ρ是Spearman秩相关，反映关联强弱，并非误差大小或因果作用。','',
          table(['道路形式','方法','N','平均H_post(nats)','平均regret(m)','Oracle命中率%','ρ(H,regret)','ρ(H,hit)'],
                [[r['scenario'],NAMES[r['method']],r['n_frames'],fmt(r['mean_post_entropy_nat'],4),fmt(r['mean_regret_m']),fmt(r['oracle_hit_pct'],2),fmt(r['rho_entropy_vs_regret']),fmt(r['rho_entropy_vs_oracle_hit'])] for r in allrows]),'',
          '[相关系数图](figures/entropy_selection_correlations.pdf) / [PNG](figures/entropy_selection_correlations.png)；[完整分组统计](entropy_selection_by_scenario.csv)。All行提供1000次scene聚类bootstrap CI；道路行仅报告描述性ρ，未用逐帧独立假设计算显著性。','',
          '## 按熵五分位查看实际错误','',
          '每个模型、每种道路内部按H_post划分Q1→Q5，Q1熵最低、Q5最高。每个模型的分位组可能是不同的帧，不能把两个模型的Q1当作同一批样本。相同熵值不强行拆开，组大小可略有差异。均值误差条按scene聚类bootstrap1000次；少于2个scene不画CI。','',
          table(['道路形式','OEL Q1平均regret','OEL Q5平均regret','OEL Q1命中率%','OEL Q5命中率%'],
                [[cat,fmt(q(cat,'oel',1)['mean_regret_m']),fmt(q(cat,'oel',5)['mean_regret_m']),fmt(q(cat,'oel',1)['oracle_hit_pct'],2),fmt(q(cat,'oel',5)['oracle_hit_pct'],2)] for cat in CATEGORIES]),'',
          '例如All中，OEL最低熵20%样本的regret约0.087m、命中率85.1%，最高熵20%约0.387m、命中率16.9%。这说明熵在该模型部分样本中有一定的错误排序作用；曲线不要求严格单调，不能把它当作误差预测公式。', '',
          '[熵—regret/selection五分位图](figures/entropy_regret_selection_quintiles.pdf) / [PNG](figures/entropy_regret_selection_quintiles.png)；[全部分位数与样本数](entropy_quintiles.csv)。','',
          '## 同一帧：熵变化是否伴随regret改善','',
          '`ΔH = H_baseline − H_OEL`，正值表示OEL熵更低；`Δregret = regret_baseline − regret_OEL`，正值表示OEL选模差距更小。两个量都按同一token计算，避免把不同帧的均值相关当作逐帧变化。','',
          table(['道路形式','参照模型','N','平均ΔH(nats)','平均Δregret(m)','ρ(ΔH,Δregret)','熵升高且regret改善的帧%'],
                [[r['scenario'],NAMES[r['baseline']],r['n_identical_frame_pairs'],fmt(r['mean_entropy_reduction_nat'],4),fmt(r['mean_regret_reduction_m']),fmt(r['rho_entropy_reduction_vs_regret_reduction']),fmt(r['regret_improves_with_entropy_increase_pct'],2)] for r in paired if r['subset']=='all_frames']),'',
          '对Planning-only而言，存在大量“熵升高但选得更好”的样本；这与原先零分候选和碰撞重评分现象一致。相关性本身不证明是谁导致了谁，零分分组也不是关闭重评分的随机控制实验。','',
          '[同token熵变化与regret变化散点图](figures/paired_entropy_change_vs_regret.pdf) / [PNG](figures/paired_entropy_change_vs_regret.png)。左上象限表示OEL熵更高但regret更低；右上象限表示熵和regret同时降低。橙点表示参照模型存在零分候选。','',
          '## 共同样本和重评分控制','',
          table(['子集','参照模型','共同N','ρ(ΔH,Δregret)','95% scene CI'],
                [[r['subset'],NAMES[r['baseline']],r['n_identical_frame_pairs'],fmt(r['rho_entropy_reduction_vs_regret_reduction']),fmt(r.get('rho_scene_ci_low'))+' ~ '+fmt(r.get('rho_scene_ci_high'))] for r in paired if r['scenario']=='All' and r['subset'] in ['common_three_models_no_zero','both_raw_entropy_certified']]),'',
          '[熵分布与共同无零分子集图](figures/entropy_distribution_and_sensitivity.pdf) / [PNG](figures/entropy_distribution_and_sensitivity.png)。共同无零分帧仍是输出之后定义的条件子集，不等价于对所有原始帧统一关闭rescore。','',
          '## 极低熵是否意味着选对','',
          '仅将项目阈值0.2用于本次最终分数熵的诊断分组，结果如下；它不能代替原始训练门控统计。','',
          table(['方法','H_post≤0.2的N','最优候选命中率%','平均regret(m)','含零分候选比例%'],
                [[NAMES[r['method']],r['n_frames'],fmt(r['oracle_hit_pct'],2),fmt(r['mean_regret_m']),fmt(r['zero_score_frame_pct'],2)] for r in low]),'',
          '这里Planning-only的低熵几乎都是错误选择。熵描述分数分布有多集中，不读取GT，也不判断候选是否合理；错误候选独占高分、或其他候选被后处理置零，同样会产生低熵。','',
          '[可追溯的低熵错误选择案例](low_entropy_wrong_selection_cases.csv)保存了真实sample token、同帧两组熵与regret，按scene去重，未修改轨迹。','',
          '## 可以怎样解释这些结果','',
          '可以据实表述：OEL内部的planning entropy对选模误差有一定关联，尤其在Straight、Curved中；Intersection较弱。OEL相对Planning-only的regret收益没有表现为稳定的熵下降，且控制共同样本/重评分后，熵变化与收益的关联很弱。因此，entropy可作为输出不确定性的描述量，不能单独解释OEL为何改善，也不能将降低entropy作为已经被这些结果验证的机制。','',
          '候选几何多样性、Oracle误差、道路与后处理均可能影响这种关系，相关列已保存。这里没有观测内部planning feature/attention，未扩展为其因果结论。','',
          '## 文件与复现','',
          '```bash','bash reviewer_case_study/scenario_experiments/mode_selection/entropy_analysis/run.sh','```','',
          '- `per_frame_entropy_selection.csv`：9,477条真实模型/帧的熵、regret、selection和可恢复性标记。',
          '- `entropy_selection_by_scenario.csv`：全部道路/模型/控制子集的关联指标。',
          '- `entropy_quintiles.csv`、`entropy_threshold_0p2.csv`：分位数与固定阈值分组。',
          '- `paired_entropy_changes.csv`、`paired_entropy_changes_by_scenario.csv`：同token变化与共同样本控制。',
          '- `entropy_probabilities.npz`、`protocol.json`、`validation_results.json`：恢复分布、精确定义与核验。','',
          '新文件仅写入独立分析目录；原始结果、权重、配置、项目源码和已有Planning数值不变。','']
    (OUT/'summary.md').write_text('\n'.join(text))
    link_report(MODE/'summary.md','entropy_analysis/summary.md')
    link_report(SCENARIO/'summary.md','mode_selection/entropy_analysis/summary.md')
    print('Wrote entropy report',OUT/'summary.md',flush=True)


if __name__=='__main__':main()
