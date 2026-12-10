#!/usr/bin/env python
"""Write the real mode-selection results without inferring hidden mechanisms."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_modes import OUT,SCENARIO,CASE,METHODS,CATEGORIES,readcsv
NAMES={'zeroshot':'Zero-shot','planning_only':'Planning-only','oel':'OEL-AD'}


def fmt(value,digits=3):
    try:return f'{float(value):.{digits}f}'
    except (TypeError,ValueError):return 'N/A'


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    metrics=readcsv(OUT/'mode_metrics_by_scenario.csv');dec=readcsv(OUT/'planning_gain_decomposition_by_scenario.csv')
    counter=readcsv(OUT/'mode_index_interventions_by_scenario.csv');support=readcsv(OUT/'rescore_support_by_scenario.csv')
    sub=readcsv(OUT/'zero_score_subgroups.csv');common=readcsv(OUT/'all_methods_no_zero_score_sensitivity.csv')
    gtcol=readcsv(OUT/'zero_score_oracle_GT_collision_by_scenario.csv')
    p={(r['scenario'],r['method']):r for r in metrics};g={(r['scenario'],r['baseline']):r for r in dec}
    s={(r['scenario'],r['method']):r for r in support}
    conditional={r['baseline_has_zero_score_mode']:r for r in sub if r['scenario']=='All' and r['baseline']=='planning_only'}
    protocol=json.loads((OUT/'protocol.json').read_text());nozero=json.loads((OUT/'rescore_support_protocol.json').read_text())
    allgain=g[('All','planning_only')]
    main_table=table(['道路形式','方法','N','实际所选Avg L2','6候选Oracle Avg L2','选模差距(m)','Oracle命中率%','分数两两排序正确率%'],
                     [[r['scenario'],NAMES[r['method']],r['n_frames'],*[fmt(r[k]) for k in ['selected_Avg_L2_m','oracle_Avg_L2_m','selection_regret_m','oracle_hit_pct','pairwise_score_order_accuracy_pct']]] for r in metrics])
    gain_table=table(['道路形式','参照模型','最终L2改善(m)','Oracle候选改善(m)','选模差距减少(m)','差距项占比%'],
                     [[r['scenario'],NAMES[r['baseline']],*[fmt(r[k]) for k in ['selected_L2_gain_m','oracle_candidate_gain_m','selection_regret_reduction_m','regret_fraction_of_mean_gain_pct']]] for r in dec])
    swap_table=table(['道路形式','参照模型','固定候选的选模项(m)','固定模式的轨迹项(m)','选模项95% scene CI'],
                     [[r['scenario'],NAMES[r['baseline']],fmt(r['fixed_candidates_selection_swap_gain_m']),fmt(r['fixed_mode_trajectory_swap_gain_m']),fmt(r['fixed_candidates_selection_swap_gain_m_ci_low'])+' ~ '+fmt(r['fixed_candidates_selection_swap_gain_m_ci_high'])] for r in dec])
    ss=conditional['True'];ns=conditional['False'];o=p[('All','oel')];b=p[('All','planning_only')];z=p[('All','zeroshot')]
    text=['# 分道路形式：候选轨迹与最终模式选择实验','',
          '**已实际评价相同3,159帧、三个模型、每帧GT command下6条候选，共56,862条候选。All、Straight、Curved、Intersection标签与上一个实验完全一致，未重分组，也未改原始结果。**','',
          '## 结论先行','',
          f"相对Planning-only，OEL的总体实际Avg L2由{fmt(b['selected_Avg_L2_m'])}降至{fmt(o['selected_Avg_L2_m'])}m；Oracle只由{fmt(b['oracle_Avg_L2_m'])}降至{fmt(o['oracle_Avg_L2_m'])}m，而选模差距由{fmt(b['selection_regret_m'])}降至{fmt(o['selection_regret_m'])}m。Oracle命中率{fmt(b['oracle_hit_pct'],2)}%→{fmt(o['oracle_hit_pct'],2)}%，最终分数两两排序正确率{fmt(b['pairwise_score_order_accuracy_pct'],2)}%→{fmt(o['pairwise_score_order_accuracy_pct'],2)}%。**现有输出显示最终选模有所改善，最佳候选本身的改善较小。**",'',
          f"但这不是原始评分头变强的充分证据：保存的分数已经经过碰撞重评分。OEL有{fmt(s[('All','oel')]['no_detection_above_rescore_threshold_pct'],2)}%的帧没有检测目标达到重评分0.5阈值，因此该阶段缺少可触发避碰惩罚的目标。Planning-only中{ss['n_frames']}帧出现零分模式，其子组贡献了总体L2差值的{fmt(ss['share_of_summed_gain_pct'],2)}%。应把这一路后处理解释与任务适应改善一起报告，不能把收益直接写成更准确的Agent理解或注意力。",'',
          '## 评估口径与可观察量','',
          '- 使用原生decoder的GT command，比较该command下6个候选；不跨越18个不同command的候选。`planning`已是累计位置，单位m，不再做cumsum；人工GT增量做一次cumsum。',
          '- 每候选仍使用 **Avg L2 = (前2点均值 + 前4点均值 + 前6点均值)/3**。实际选中模式通过与真实`final_planning`逐点匹配恢复；9,477个模型/帧均唯一匹配，且与保存分数argmax一致。',
          '- Oracle=min(6候选Avg L2)，仅是事后人工GT诊断；没有碰撞可行性过滤，也不可部署时访问GT来选模式。选模差距=实际L2−Oracle。',
          '- Oracle命中率：实际候选误差在Oracle的1e-6m以内。两两排序正确率：在GT误差可区分的候选对中，高分应对应较低误差；分数相同记0.5，再先对帧内候选对平均、后对帧平均。',
          '- `planning_score`是GT command分数经原生collision rescore后再sigmoid的值；既不是重评分前logits，也不是归一化的互斥模式概率。因此不对它直接做概率校准/NLL解释。',
          '- 所有均值分母和scene聚类bootstrap CI保存在CSV；额外保存候选端点多样性、Oracle并列模式数、0.1m近Oracle命中率，避免只靠单个命中率解释。','',
          '## All与三类道路的实际指标','',main_table,'',
          '[候选质量与选模差距图](figures/candidate_quality_and_regret.pdf) / [PNG](figures/candidate_quality_and_regret.png)；[模式选择与分数排序图](figures/mode_selection_quality.pdf) / [PNG](figures/mode_selection_quality.png)。','',
          '## 分解一：候选Oracle与选模差距','',
          '`参照模型最终L2 − OEL最终L2 = (参照Oracle − OEL Oracle) + (参照选模差距 − OEL选模差距)`。这是逐帧严格成立的代数恒等式，不是因果贡献比例。','',gain_table,'',
          f"总体相对Planning-only的{fmt(allgain['selected_L2_gain_m'])}m改善中，Oracle项为{fmt(allgain['oracle_candidate_gain_m'])}m、差距项为{fmt(allgain['selection_regret_reduction_m'])}m（代数占比{fmt(allgain['regret_fraction_of_mean_gain_pct'],2)}%）。Straight与Curved的差距项都占较大部分。Intersection的差距减少CI为[{fmt(g[('Intersection','planning_only')]['selection_regret_reduction_m_ci_low'])}, {fmt(g[('Intersection','planning_only')]['selection_regret_reduction_m_ci_high'])}]m，包含0，不宜将路口选模改善表述为稳健结论。",'',
          '关键区别：Oracle只看最好的那条候选，其余候选轨迹本身变好，也可能缩小选模差距，即使模式编号完全没变。因此不能把上表84%或91%的代数占比直接叫作“模式选择造成的提升比例”。','',
          '[代数分解图](figures/planning_gain_decomposition.pdf)；[完整分解与配对CI](planning_gain_decomposition_by_scenario.csv)。','',
          '## 分解二：固定候选再交换模式编号','',
          '已实际读取三个对应checkpoint，验证固定`plan_anchor`数组逐元素完全一致，形状均为[3,6,6,2]。因此允许在输出层固定某模型6条候选，只换另一模型最终选择的模式编号。比较的是相同anchor编号，不交换隐空间特征或attention，也不重新计算另一模型的碰撞分数。','',
          '对参照B与OEL O，记E(C,S)为候选来自C、所选模式编号来自S的误差。选模项取`[(E(B,B)−E(B,O))+(E(O,B)−E(O,O))]/2`；轨迹项取`[(E(B,B)−E(O,B))+(E(B,O)−E(O,O))]/2`。这是对两种替换顺序的对称平均，二者仍严格相加为观测总差值，但不是训练机制的因果效应。','',swap_table,'',
          f"相对Planning-only，总体固定候选的选模项为{fmt(allgain['fixed_candidates_selection_swap_gain_m'])}m，固定模式的轨迹项为{fmt(allgain['fixed_mode_trajectory_swap_gain_m'])}m，支持其主要收益体现在最终模式选择。相对Zero-shot，对应为{fmt(g[('All','zeroshot')]['fixed_candidates_selection_swap_gain_m'])}与{fmt(g[('All','zeroshot')]['fixed_mode_trajectory_swap_gain_m'])}m，轨迹形状变化也十分重要。路口中相对Zero-shot的选模项为{fmt(g[('Intersection','zeroshot')]['fixed_candidates_selection_swap_gain_m'])}m，不能声称该组单靠模式编号改变就改善。",'',
          '[固定候选/模式交换矩阵图](figures/mode_index_interventions.pdf)；[全部3×3交换结果](mode_index_interventions_by_scenario.csv)；[anchor核验](anchor_alignment.json)。','',
          '## 为什么必须排查碰撞重评分','',
          '原生rescore只使用检测原始分类置信度≥0.5的目标，并对预测发生碰撞的候选减999，sigmoid后可能数值下溢为0。此次重新读取三个原始results.pkl的`cls_scores`，使用乘centerness之前的分类置信度；不使用质量加权的`scores_3d`替代。原decoder先按原始分类分数取top300，这些输出保留全900-query的最大分类分数，因此最大分数<0.5可判断没有query达到阈值。','',
          table(['道路形式','方法','N','无目标达到rescore阈值%','存在零分候选帧%','Oracle候选为零分帧%'],
                [[r['scenario'],NAMES[r['method']],r['n_frames'],*[fmt(r[k],2) for k in ['no_detection_above_rescore_threshold_pct','has_zero_score_mode_pct','oracle_score_is_zero_pct']]] for r in support]),'',
          '分数为0本身不能恢复重评分前logits或逐模式被屏蔽的具体原因；本文称“观测零分”，而非假定每个零分都已证实由某一个错误Agent导致。无高置信目标的帧中，碰撞后处理缺少可用目标；这与OEL检测置信度下降相伴，不能解释为感知性能提升。','',
          table(['Planning-only子组','N','P-only Avg L2','OEL Avg L2','平均改善(m)','占总体累计差值%'],
                [['有零分模式' if r['baseline_has_zero_score_mode']=='True' else '无零分模式',r['n_frames'],fmt(r['baseline_selected_Avg_L2_m']),fmt(r['OEL_selected_Avg_L2_m']),fmt(r['mean_gain_m']),fmt(r['share_of_summed_gain_pct'],2)] for r in [ns,ss]]),'',
          f"357帧的{fmt(ss['mean_gain_m'])}m平均差值与其余2802帧的{fmt(ns['mean_gain_m'])}m差值不同。这是观测分组的算术集中度；零分子组是模型输出之后定义的，不能当作关闭rescore的控制实验或因果估计。",'',
          '进一步用原项目未来人工GT框碰撞协议，检查“被保存为零分的Oracle候选”：','',
          table(['方法','零分Oracle帧数','按GT框协议无碰撞帧数','无碰撞比例%'],
                [[NAMES[r['method']],r['n_zero_score_oracle_frames'],r['n_zero_score_oracle_frames_without_GT_box_collision'],fmt(r['zero_score_oracle_GT_collision_free_pct'],2)] for r in gtcol if r['scenario']=='All']),'',
          '这里的无碰撞仅指原项目有限时域、离散采样框协议。它说明部分零分候选在该GT碰撞指标下本可接受，但不意味着删除避碰后处理总是安全，也不恢复原始未保存的评分。','',
          f"再限制到三个模型均无零分候选的相同{nozero['n_joint_no_zero_score_frames']}帧，指标如下（此子集仍是观测敏感性分析）：",'',
          table(['方法','共同N','实际Avg L2','Oracle Avg L2','选模差距(m)','Oracle命中率%'],
                [[NAMES[r['method']],r['n_identical_common_frames'],*[fmt(r[k]) for k in ['selected_Avg_L2_m','oracle_Avg_L2_m','selection_regret_m','oracle_hit_pct']]] for r in common if r['scenario']=='All']),'',
          '[重评分支持图](figures/rescore_support.pdf)；[分场景置信度统计](rescore_support_by_scenario.csv)；[零分子组](zero_score_subgroups.csv)；[共同无零分敏感性统计](all_methods_no_zero_score_sensitivity.csv)；[零分Oracle的GT框碰撞检查](zero_score_oracle_GT_collision_by_scenario.csv)。','',
          '## 对论文解释的建议与证据边界','',
          '可以据实表述：OEL在当前保存结果中提高了最终模式选择与GT轨迹误差的一致性，尤其相对Planning-only，规划收益主要出现在选模差距缩小的样本；固定候选后交换最终模式编号也支持这一输出层解释。','',
          '同时必须限定：这种改善包含碰撞重评分的影响，与检测置信度及避碰候选屏蔽变化高度相关。没有重评分前logits和统一后处理重推理，不能宣称原始评分头本身更强，更不能由此证明“时空一致性改善→attention变化→planning提升”的因果链。对Zero-shot的比较还存在历史correct_ego_box_offset=True与另两组False的已知混杂。','',
          '下一步若需单独回答原始评分头是否改善，应保存同一批帧的重评分前planning logits，统一decoder配置，比较raw argmax与post-rescore argmax；本实验没有伪造或反推缺失logits。','',
          '## 文件与复现','',
          '```bash','bash reviewer_case_study/scenario_experiments/mode_selection/run.sh','```','',
          '- `per_candidate_metrics.csv`：56,862条真实候选的分数、Avg及1/2/3s误差。',
          '- `per_frame_mode_metrics.csv`：9,477条模型/帧记录，真实选择、Oracle、差距与排序指标。',
          '- `aligned_mode_outputs.npz`：按token对应的原始候选、分数、GT和模式编号，供独立复算；无人工改动。',
          '- `protocol.json`、`anchor_alignment.json`、`validation_results.json`：协议、模式索引一致性和核验结果。',
          '- 其余CSV保存分场景分解、输出模式交换和重评分观测统计。','',
          '所有新文件仅写入本目录，原始结果、权重、配置和项目源码不变。候选轨迹本身已经保存，无需重新训练模型。','']
    (OUT/'summary.md').write_text('\n'.join(text))
    parent=SCENARIO/'summary.md';source=parent.read_text()
    start='<!-- MODE_SELECTION_STUDY -->';end='<!-- END_MODE_SELECTION_STUDY -->'
    if start in source:
        source=source[:source.index(start)]+source[source.index(end)+len(end):].lstrip('\n')
    block=start+'\n**新增：候选轨迹评分与模式选择实验**见[分道路形式诊断](mode_selection/summary.md)，含候选Oracle、实际选模、固定候选模式交换和碰撞重评分核查。\n'+end+'\n\n'
    first,newline,rest=source.partition('\n')
    parent.write_text(first+'\n\n'+block+rest.lstrip('\n'))
    print('Wrote',OUT/'summary.md',flush=True)


if __name__=='__main__':main()
