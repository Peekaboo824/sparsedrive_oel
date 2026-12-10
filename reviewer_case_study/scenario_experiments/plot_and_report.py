#!/usr/bin/env python
"""Plot road-form-only scenario statistics and regenerate the independent report."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import box

CASE = Path(__file__).resolve().parents[1]
ROOT = CASE.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE))
from analyze import load
from road_geometry import RoadGeometry, CATEGORIES
METHODS = ['zeroshot', 'planning_only', 'oel']
NAMES = ['Zero-shot', 'Planning-only', 'OEL-AD']
COLORS = ['#7a8290', '#df9344', '#258a85']
CATS = ['All'] + CATEGORIES


def readcsv(name):
    return list(csv.DictReader(open(OUT / name)))


def fmt(value, n=3):
    try:
        return f'{float(value):.{n}f}'
    except (TypeError, ValueError):
        return 'N/A'


def table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |',
                      '| ' + ' | '.join(['---'] * len(header)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    e1 = readcsv('experiment1_planning_by_scenario.csv')
    e2 = readcsv('experiment2_consistency_by_scenario.csv')
    labels = readcsv('scenario_labels.csv')
    migration = readcsv('road_reclassification.csv')
    stats = json.loads((OUT / 'experiment1_statistics.json').read_text())
    cs = json.loads((OUT / 'experiment2_statistics.json').read_text())
    protocol = json.loads((OUT / 'classification_protocol.json').read_text())
    case = json.loads((OUT / 'experiment3_manifest.json').read_text())
    figdir = OUT / 'figures'
    figdir.mkdir(exist_ok=True)
    p = {(r['scenario'], r['method']): r for r in e1 if r['grouping'] == 'primary'}
    c = {(r['scenario'], r['method'], r['threshold']): r for r in e2 if r['grouping'] == 'primary'}
    width = .25
    x = np.arange(len(CATS))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for mi, (m, name, color) in enumerate(zip(METHODS, NAMES, COLORS)):
        values = np.array([float(p[(cat, m)]['Avg_L2_m']) for cat in CATS])
        low = np.array([float(p[(cat, m)]['Avg_L2_scene_bootstrap_ci_low']) for cat in CATS])
        high = np.array([float(p[(cat, m)]['Avg_L2_scene_bootstrap_ci_high']) for cat in CATS])
        axs[0].bar(x + (mi - 1) * width, values, width, label=name, color=color,
                   yerr=np.stack([np.maximum(0, values - low), np.maximum(0, high - values)]), capsize=2)
        axs[1].bar(x + (mi - 1) * width, [float(p[(cat, m)]['Avg_Collision_pct']) for cat in CATS],
                   width, label=name, color=color)
    for ax in axs:
        ax.set_xticks(x, [cat + '\nN=' + p[(cat, 'zeroshot')]['n_frames'] for cat in CATS])
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)
    axs[0].set(ylabel='Avg planning L2 (m)', title='Planning L2 (95% scene bootstrap CI)')
    axs[1].set(ylabel='Avg box collision rate (%)', title='Planning collision rate')
    fig.suptitle('Road-form evaluation | Avg = mean of cumulative 1s / 2s / 3s metrics', fontsize=11)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(figdir / ('experiment1_planning.' + suffix), dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(10, 7.4), gridspec_kw={'height_ratios': [2, 1]})
    for mi, (m, name, color) in enumerate(zip(METHODS, NAMES, COLORS)):
        values = [float(c[(cat, m, '0.05')]['agent_mean_consistency_L2'])
                  if c[(cat, m, '0.05')]['agent_mean_consistency_L2'] else np.nan for cat in CATS]
        axs[0].bar(x + (mi - 1) * width, values, width, color=color, label=name)
    axs[0].set_xticks(x, [cat + '\nAgent pairs=' + c[(cat, 'oel', '0.05')]['n_common_gt_agent_pairs'] for cat in CATS])
    axs[0].set(ylabel='Mean temporal consistency L2 (m)',
               title='Low-confidence diagnostic (score >= 0.05), same GT agents')
    axs[0].legend()
    for q, (threshold, color) in enumerate([('0.2', '#58667b'), ('0.05', '#8cbbb7')]):
        axs[1].bar(x + (q - .5) * .35,
                   [float(c[(cat, 'oel', threshold)]['frame_pair_coverage_pct']) for cat in CATS],
                   .35, label='score >= ' + threshold, color=color)
    axs[1].set_xticks(x, CATS)
    axs[1].set(ylabel='Common-frame coverage (%)', title='Coverage relative to eligible adjacent frame pairs')
    axs[1].legend()
    for ax in axs:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('Road-form geometric consistency | All is the aggregate', fontsize=11)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(figdir / ('experiment2_consistency.' + suffix), dpi=180)
    plt.close(fig)

    # Independent geometry examples, chosen without access to model errors.
    infos = sorted(load(ROOT / 'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'], key=lambda i: i['timestamp'])
    geometry = RoadGeometry(ROOT)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.5))
    examples = []
    for ax, cat in zip(axs, CATEGORIES):
        candidates = [r for r in labels if r['scenario'] == cat and r['road_geometry_low_support'] == 'False']
        candidates.sort(key=lambda r: (float(r['map_bend_deg_per_30m']), r['sample_token']))
        r = candidates[len(candidates) // 2]
        j = int(r['dataset_index'])
        xy = np.array([i['ego2global_translation'][:2] for i in infos[j:j + 7]])
        origin = xy[0]
        local = xy - origin
        lane, length, variation, bend = geometry.lane_window(r['map_lane_token'], int(r['map_lane_point_index']))
        lane = lane - origin
        extent = max(20., float(np.abs(local).max()) + 5, float(np.abs(lane).max()) + 5)
        clipped = geometry.intersections.intersection(box(origin[0] - extent, origin[1] - extent,
                                                         origin[0] + extent, origin[1] + extent))
        for part in list(clipped.geoms) if hasattr(clipped, 'geoms') else [clipped]:
            if hasattr(part, 'exterior') and not part.is_empty:
                ax.add_patch(MplPolygon(np.array(part.exterior.coords) - origin, fc='#d8e4ea', ec='#99aabb', alpha=.7))
        ax.plot(lane[:, 0], lane[:, 1], '-', c='#366aa5', lw=2)
        ax.plot(local[:, 0], local[:, 1], '-o', c='#287a57', ms=3, lw=2)
        ax.scatter(0, 0, marker='*', s=90, c='black')
        ax.set(xlim=(-extent, extent), ylim=(-extent, extent), xlabel='Global x relative to ego (m)',
               ylabel='Global y relative to ego (m)', title=f'{cat}\nMap tangent variation: {bend:.1f} deg / 30m')
        ax.set_aspect('equal')
        ax.grid(alpha=.15)
        examples.append(r)
    fig.legend(handles=[Line2D([], [], color='#366aa5', label='Map lane centerline'),
                        Line2D([], [], color='#287a57', marker='o', label='Human GT ego path')],
               loc='lower center', ncol=2)
    fig.suptitle('Road forms from the map | Shaded areas: map-labelled intersections', fontsize=11)
    fig.tight_layout(rect=(0, .13, 1, .95))
    for suffix in ['png', 'pdf']:
        fig.savefig(figdir / ('scenario_classification_examples.' + suffix), dpi=170)
    plt.close(fig)
    with open(OUT / 'scenario_classification_examples.csv', 'w') as f:
        w = csv.DictWriter(f, examples[0].keys()); w.writeheader(); w.writerows(examples)

    paper = []
    for cat in CATS:
        row = {'scenario': cat, 'n_frames': p[(cat, 'oel')]['n_frames'], 'n_scenes': p[(cat, 'oel')]['n_scenes']}
        for m in METHODS:
            row[m + '_Avg_L2_m'] = p[(cat, m)]['Avg_L2_m']
            row[m + '_Avg_Collision_pct'] = p[(cat, m)]['Avg_Collision_pct']
        paper.append(row)
    with open(OUT / 'manuscript_planning_table.csv', 'w') as f:
        w = csv.DictWriter(f, paper[0].keys()); w.writeheader(); w.writerows(paper)

    rel = Path(case['figure_pdf']).relative_to(OUT)
    alignment = list(csv.DictReader(open(Path(case['figure_pdf']).parent / 'native_alignment.csv')))
    nativepaths = []
    for m in METHODS:
        a = next(r for r in alignment if r['method'] == m and r['sample_token'] == case['sample_token'])
        b = next(r for r in alignment if r['method'] == m and r['sample_token'] == case['next_sample_token'])
        base = rel.parent / 'native' / m
        nativepaths.append([m, f"[当前帧]({base}/combine/{int(a['dataset_index']):04d}.jpg)",
                            f"[下一帧]({base}/combine/{int(b['dataset_index']):04d}.jpg)"])
    primary_coverage = c[('All', 'oel', '0.2')]
    primary_parts = '、'.join(cat + c[(cat, 'oel', '0.2')]['n_common_gt_agent_pairs'] for cat in CATEGORIES)
    most_error = max(CATEGORIES, key=lambda cat: float(p[(cat, 'zeroshot')]['Avg_L2_m']))
    most_collision = max(CATEGORIES, key=lambda cat: float(p[(cat, 'zeroshot')]['Avg_Collision_pct']))
    improved_consistency = [cat for cat in CATEGORIES if float(c[(cat, 'oel', '0.05')]['agent_mean_consistency_L2']) < float(c[(cat, 'planning_only', '0.05')]['agent_mean_consistency_L2'])]
    text = ['# 道路形式分类：三个场景实验', '',
            '**当前版本统一按道路形式分类，所有图表仅列 All、Straight、Curved、Intersection。All是总体汇总；其余三类互斥且穷尽全部有效样本。**', '',
            '## 共用数据与分类依据', '',
            '三模型可靠共同对应3,723帧，其中3,159帧、94个Boston validation场景具有完整未来GT。本次没有增删有效帧，也没有改动逐帧Planning误差或碰撞标记；仅重新分类、汇总和绘图。所有跨模型匹配仍使用可靠sample token，未假设数组索引对应。该验证集为项目自定义Boston 8:2划分。', '',
            '- **Intersection**：当前至未来六步的人工GT自车全局路径与nuScenes地图中`road_segment.is_intersection=True`的区域相交；停止在该区域内的点同样算路口。这表示评估片段经过的道路形式，不局限于当前瞬时位置。',
            '- **Straight / Curved**：不满足Intersection时，使用当前真实全局位置最近的CAR车道中心线，排除路口connector。按SDK以0.5m间隔离散，截取最多30m的局部弧长窗口，计算地图切向角的绝对变化总量，并除以实际窗口长度归一化到30m。≤10°/30m为Straight，>10°/30m为Curved。',
            '- 三类优先级：Intersection→Curved→Straight。分类不使用车速、自车转向角变化、命令或任何模型预测；静止车辆也使用所在位置的地图几何。阈值在重新汇总各模型分组指标前固定。', '',
            f"地图共有{protocol['intersection_polygons']}个路口多边形、{protocol['mapped_CAR_lanes']}条CAR车道。距离最近中心线>5m，或可用中心线窗口<5m的非路口样本标记为地图支持较弱，共{protocol['n_low_support_frames']}帧；按用户要求仍纳入三类。对这部分样本，最近地图车道仅是道路形式近似，详见逐帧距离与窗口长度。另保存[排除弱地图支持样本的敏感性统计](experiment1_map_support_sensitivity.csv)，不能把远处道路近似当作精确车道归属。", '',
            '[道路几何示例图](figures/scenario_classification_examples.pdf)；[完整分类协议](classification_protocol.json)；[逐帧标签](scenario_labels.csv)。分类为帧级评估片段，同一scene token可出现多个类别。', '',
            '## 原动作类别如何重新归入道路类别', '',
            '不是将原动作类别整体合并到某一类，而是逐帧重新读取地图。原Straight/Curved也改用同一套地图规则，以保证定义一致。旧混合版本仅保存在`legacy_mixed_classification/`供追溯。', '',
            table(['旧类别', '原帧数', '→Straight', '→Curved', '→Intersection'],
                  [[r['old_mixed_category'], r['n_frames'], r['Straight'], r['Curved'], r['Intersection']] for r in migration]), '',
            '[新旧分类汇总CSV](road_reclassification.csv)；[逐帧对应CSV](road_reclassification_frames.csv)。', '',
            '## 实验1：Scenario-based Planning Evaluation', '',
            '主指标保持项目原生avg定义：**Avg L2 = (L2_1s + L2_2s + L2_3s)/3**，三个时域分别为前2/4/6点L2均值，再对该类别相同有效帧平均，单位m。**Avg Collision = (Col_1s + Col_2s + Col_3s)/3**，三个时域分别取前2/4/6步碰撞标记均值，主表以百分数表示。', '',
            'L2使用真实final_planning和累计增量GT。碰撞沿用原项目PlanningMetric的未来人工GT框、Ego尺寸及朝向、多边形相交、排除同一步GT自车已碰撞的事件。名义0.5s的未来六步和所有模型输出均保持原值。1/2/3s指标及六步任意碰撞比例仅保留为补充。', '',
            table(['道路形式', '帧数', 'Zero Avg L2(m)', 'P-only Avg L2(m)', 'OEL Avg L2(m)', 'Zero Avg Col%', 'P-only Avg Col%', 'OEL Avg Col%'],
                  [[r['scenario'], r['n_frames'], *[fmt(r[m + '_Avg_L2_m']) for m in METHODS],
                    *[fmt(r[m + '_Avg_Collision_pct']) for m in METHODS]] for r in paper]), '',
            f"回答 **When does the source model fail?** 在这套纯道路分类下，Zero-shot平均L2最高的是{most_error}（{fmt(p[(most_error, 'zeroshot')]['Avg_L2_m'])}m）；平均碰撞率最高的是{most_collision}（{fmt(p[(most_collision, 'zeroshot')]['Avg_Collision_pct'])}%）。这是给定验证集的描述性结果，组内停车/行驶构成、样本相关性也会影响均值，不能单独解释为道路形状的因果作用。", '',
            *[f"- {cat}：Zero-shot→OEL的Avg L2为{fmt(p[(cat, 'zeroshot')]['Avg_L2_m'])}→{fmt(p[(cat, 'oel')]['Avg_L2_m'])}m，Avg Collision为{fmt(p[(cat, 'zeroshot')]['Avg_Collision_pct'])}%→{fmt(p[(cat, 'oel')]['Avg_Collision_pct'])}%。" for cat in CATEGORIES], '',
            '平均指标按实际帧数加权，因此三个类别加权回All必须与重分类前相同。L2误差条按scene聚类bootstrap1000次；配对增益在同一scene上重采样。不能将分组scene数相加当作总scene数。', '',
            '[更新后的Planning图](figures/experiment1_planning.pdf) / [PNG](figures/experiment1_planning.png)；[论文主表CSV](manuscript_planning_table.csv)；[完整指标与CI](experiment1_planning_by_scenario.csv)。', '',
            '## 实验2：Scenario-based Geometric Consistency Evaluation', '',
            '采用同一套道路标签。所有关联、GT实例身份和几何误差沿用已核验结果，评价三个模型在当前/下一帧均匹配成功的共同GT目标。将最高分Motion模式的首个预测点变换到下一帧LiDAR，比较下一帧模型检测中心；另保留预测/检测对人工GT的误差。下一帧检测是模型输出，不是人工GT。', '',
            f"主协议score≥0.2共有{primary_coverage['n_common_gt_agent_pairs']}个共同Agent对、{primary_coverage['n_frame_pairs_with_common_agents']}个共同帧对（{primary_parts}）。无共同目标的类别记N/A，不作为零误差。", '',
            table(['道路形式', '共同Agent对', '共同帧对', '覆盖率%', 'Zero一致性L2(m)', 'P-only一致性L2(m)', 'OEL一致性L2(m)'],
                  [[cat, c[(cat, 'oel', '0.2')]['n_common_gt_agent_pairs'], c[(cat, 'oel', '0.2')]['n_frame_pairs_with_common_agents'], fmt(c[(cat, 'oel', '0.2')]['frame_pair_coverage_pct']),
                    *[fmt(c[(cat, m, '0.2')]['agent_mean_consistency_L2']) for m in METHODS]] for cat in CATS]), '',
            '**score≥0.05低置信度诊断**另列如下，不能当作主阈值下的检测性能恢复：', '',
            table(['道路形式', '共同Agent对', '共同帧对', 'Zero一致性L2(m)', 'P-only一致性L2(m)', 'OEL一致性L2(m)', 'Zero配对Avg L2', 'P-only配对Avg L2', 'OEL配对Avg L2'],
                  [[cat, c[(cat, 'oel', '0.05')]['n_common_gt_agent_pairs'], c[(cat, 'oel', '0.05')]['n_frame_pairs_with_common_agents'],
                    *[fmt(c[(cat, m, '0.05')]['agent_mean_consistency_L2']) for m in METHODS],
                    *[fmt(c[(cat, m, '0.05')]['planning_Avg_L2_same_frames_m']) for m in METHODS]] for cat in CATS]), '',
            '回答 **What changes alongside planning improvement?** 低置信度诊断中，OEL相对Planning-only平均一致性改善的道路类别为：' + ('、'.join(improved_consistency) if improved_consistency else '无') + '。应以重新归类后的总体结果解释，不能继续沿用旧Turning子组结论。共同Agent一致性与全部验证帧Planning均值分母不同；CSV保存对应共同帧的Avg L2和Avg Collision。相关性或局部正例都不足以证明因果链条。', '',
            '[更新后的一致性图](figures/experiment2_consistency.pdf) / [PNG](figures/experiment2_consistency.png)；[完整统计](experiment2_consistency_by_scenario.csv)；[逐Agent数据](per_agent_consistency_with_scenario.csv)。', '',
            '## 实验3：Representative Case Study', '',
            f"案例数值筛选条件保持：Zero-shot Avg L2≥2m、OEL Avg L2≤1m、绝对改善≥1m且相对改善≥50%、OEL无碰撞事件；同一相关GT Agent的一致性和预测对next GT误差均改善≥0.2m。主阈值0.2符合{cs['primary_case_count']}个，0.05诊断符合{cs['sensitivity_case_count']}个。道路重分类不改变数值入选条件；优先有实际位移、且与GT路径接近的案例。", '',
            f"- 道路形式：**{case['scenario']}**；Scene：{case['scene_name']}，scene token `{case['scene_token']}`。",
            f"- Sample token：`{case['sample_token']}`；下一帧：`{case['next_sample_token']}`。",
            f"- Singapore source→Boston；关键GT目标为{case['GT_class']}，instance index {case['GT_instance_index']}。",
            f"- nuScenes整个scene的原始描述：{case['scene_description']}。", '',
            table(['方法', 'Avg Planning L2(m)', 'Avg Col%', '一致性L2(m)', '预测对next GT(m)', '检测对next GT(m)', 'Agent ADE/FDE 3s(m)'],
                  [[r['method'], fmt(r['Planning_Avg_L2_m']), fmt(r['Planning_Avg_Collision_pct']), fmt(r['Consistency_L2_m']), fmt(r['Prediction_to_next_GT_m']), fmt(r['Next_detection_to_GT_m']), fmt(r['Agent_ADE_3s_m']) + ' / ' + fmt(r['Agent_FDE_3s_m'])] for r in case['metrics']]), '',
            '该帧自车GT执行右转，关键车近似静止。Zero-shot预测该车持续前行，自车规划未跟上GT转弯进度；OEL的关键车预测与自车规划误差同时降低。“右转”是案例动作描述，不再是道路分类。Planning-only在本帧规划更好，不能称此例OEL优于第三组。', '',
            f"**低置信度诊断限制**：OEL关键目标当前/下一帧分数约0.171/0.070，未通过0.2主协议，原生0.3图中可能不显示。诊断图使用真实低分输出并明确标注；人工GT核验{case['manual_future_points_verified']}个位置点，最大差异{case['manual_GT_max_discrepancy_m']:.5f}m。", '',
            f'[代表案例PDF]({rel}) / [PNG]({rel.with_suffix(".png")})。上排直接复用未修改原生Visualizer的BEV，中排为真实Planning/GT与关键Agent Motion/GT，下排为变换后的预测下一帧位置、下一帧检测和人工GT。', '',
            table(['方法', '原生当前图', '原生下一帧图'], nativepaths), '',
            '## 复现与核验', '',
            '完整运行：', '', '```bash', 'bash reviewer_case_study/scenario_experiments/run_experiments.sh', '```', '',
            '仅重分类并复用已核验逐帧误差：运行evaluate_planning.py --reclassify-roads，然后依次运行evaluate_consistency.py、render_case.py --reuse-native、plot_and_report.py与validate_experiments.py。原生图复用已有结果，代表案例图更新道路标签。', '',
            '新增代码及输出均位于reviewer_case_study。三个原始results.pkl、项目原配置、模型权重和原生可视化源码均未修改。验证包括全部3159个token守恒、逐帧指标未变、三类加权回All、地图分类复算、新旧对应数量与共同GT身份。', '',
            '已有实验限制：给定Zero-shot与另两组的历史重评分配置不完全相同；本次分类调整没有消除该混杂。报告为真实给定结果的道路形式分解，不扩展为注意力或内部特征变化的因果结论。', '']
    (OUT / 'summary.md').write_text('\n'.join(text))
    # Retain the completed independent source-domain extension on regeneration.
    source_study = OUT / 'source_domain_evaluation'
    if (source_study / 'combined_domain_planning.csv').exists():
        import subprocess
        for script in ['plot_source_comparison.py', 'report_source_comparison.py']:
            subprocess.run([sys.executable, str(source_study / script)], check=True)
    print('ROAD-FORM FIGURES AND REPORT DONE', OUT / 'summary.md', flush=True)


if __name__ == '__main__':
    main()
