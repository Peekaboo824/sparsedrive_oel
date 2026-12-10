#!/usr/bin/env python
"""Write the domain-comparison protocol and update the existing report additively."""
import csv,json,sys
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;SCENARIO=OUT.parent
CATS=['All','Straight','Curved','Intersection'];METHODS=['source','zeroshot','planning_only','oel']


def read(p):return list(csv.DictReader(open(p)))
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
 plan=json.loads((OUT/'evaluation_plan.json').read_text());v=json.loads((OUT/'source_metric_validation.json').read_text());assert v['finished'];rows=read(OUT/'combined_domain_planning.csv');by={(r['scenario'],r['setting']):r for r in rows};source=read(OUT/'source_per_frame_planning.csv');target=read(SCENARIO/'per_frame_planning.csv')
 data=[]
 for cat in CATS:
  rr=[by[(cat,m)] for m in METHODS];data.append([cat,rr[0]['n_frames'],rr[1]['n_frames']]+[f"{float(r['Avg_L2_m']):.3f} / {float(r['Avg_Collision_pct']):.3f}" for r in rr])
 tab=table(['Road form','Singapore N','Boston N','Source reference* L2 / Col%','Zero-shot L2 / Col%','Planning-only L2 / Col%','OEL-AD L2 / Col%'],data)
 checks=[]
 for worker in [0,1]:checks.append(json.loads((OUT/('progress_worker'+str(worker)+'.json')).read_text()));assert checks[-1]['finished']
 parity=[]
 for f in OUT.glob('batch_parity_worker*.json'):parity+=json.loads(f.read_text())
 pd={'n_calibration_frames':len(parity),'n_calibration_scenes':len({r['scene_token'] for r in parity}),'selected_mode_mismatches':sum(not r['selected_mode_equal'] for r in parity)}
 for k in ['candidate_max_abs_m','raw_logit_max_abs','final_point_max_L2_m']:pd[k+'_percentiles_50_95_100']=np.percentile([r[k] for r in parity],[50,95,100]).tolist()
 (OUT/'batch_parity_summary.json').write_text(json.dumps(pd,indent=2))
 fallback=json.loads((OUT/'single_scene_fallback_manifest.json').read_text()) if (OUT/'single_scene_fallback_manifest.json').exists() else {'n_scenes':0,'n_frames':0}
 support=sum(str(r['road_geometry_low_support']).lower()=='true' for r in source)
 comparisons=[]
 for cat in CATS:
  s=by[(cat,'source')];z=by[(cat,'zeroshot')];o=by[(cat,'oel')]
  comparisons.append(f"- **{cat}**：源域训练参考→Boston Zero-shot，Avg L2为{float(s['Avg_L2_m']):.3f}→{float(z['Avg_L2_m']):.3f}m，Avg Collision为{float(s['Avg_Collision_pct']):.3f}%→{float(z['Avg_Collision_pct']):.3f}%；Boston上OEL为{float(o['Avg_L2_m']):.3f}m / {float(o['Avg_Collision_pct']):.3f}%。")
 rankL=max(CATS[1:],key=lambda c:float(by[(c,'zeroshot')]['Avg_L2_m']));rankC=max(CATS[1:],key=lambda c:float(by[(c,'zeroshot')]['Avg_Collision_pct']))
 fallbacktext=(f"校准帧中出现模式选择差异的{fallback['n_scenes']}个完整场景（{fallback['n_frames']}个推理帧）使用已保存的B=1原生时序结果回退；未依据GT误差方向决定回退。完整批处理结果和回退前后变化均保留。" if fallback['n_scenes'] else '校准结果完整保存，主结果使用原生批处理预测。')
 text='\n'.join([
 '# Source-domain reference 与 Boston Planning 对比','',
 '**新增源域柱为 Singapore 训练场景参考，不能称为源域独立 validation/test 结果。** 用户已明确选择此标注方式。原 Boston 三模型逐帧结果保持原值。','',
 '## 样本与设置','',
 f"- 使用源模型权重 `{plan['checkpoint']}`，严格加载全部state_dict，eval模式、原生FP16推理。没有训练、微调或更改权重。",
 f"- checkpoint元数据中的训练ann_file：`{plan['source_checkpoint_training_annotation_in_metadata']}`；该路径对应本地可用的Singapore训练划分。元数据中的val/test为Boston，并非Singapore held-out。",
 f"- 已核对nuScenes scene/log元数据：全部可用Singapore共{plan['n_scenes']}个scene，均包含于源权重记录的训练划分。无独立Singapore场景可以直接充当源域验证集。",
 f"- 实际推理全部{plan['n_frames']:,}帧、{plan['n_scenes']}个scene；{len(source):,}帧有完整六步未来人工GT参与主评估。Boston原三方法为共同有效的{len(target):,}帧、94个scene。两城市帧不配对，各组使用各自有效样本。",
 f"- Singapore包括：{json.dumps(plan['location_counts'],ensure_ascii=False)}。",
 '- 同一source checkpoint在Singapore与Boston Zero-shot采用同一corrected decoder：`use_rescore=True, correct_ego_box_offset=True`。原Planning-only/OEL Boston结果采用历史`correct_ego_box_offset=False`，既有解码混杂仍然存在；不能将所有差异归因于适应损失。','',
 '## 评价协议','',
 '- 轨迹选择沿用原生gt_ego_fut_cmd导航命令，在对应命令下从六个候选模式选择，经collision-aware re-scoring后输出final_planning；源域与既有Zero-shot采用同一协议。',
 '- Avg L2 = (L2_1s + L2_2s + L2_3s)/3，三个时域各取未来前2/4/6点的均值。轨迹沿用原生Planning decoder累计增量与GT当前LiDAR平面米制坐标；不是仅取3s端点，也不是把六点等权平均后改名Avg。',
 '- Avg Collision = (Col_1s + Col_2s + Col_3s)/3，以百分数表示。使用原生PlanningMetric未来人工GT有向框碰撞逻辑，排除同一步GT ego已碰撞的事件。并非“整条轨迹是否发生一次碰撞”的场景频率。',
 '- All为总体聚合；Straight/Curved/Intersection互斥且穷尽。与Boston复用完全相同地图规则：GT当前至六步路径与官方路口多边形相交则Intersection；否则最近CAR车道最多30m局部中心线累计绝对角变率>10°/30m为Curved，其余Straight。使用Singapore的三张官方地图，不沿用Boston地图。',
 f'- 源域非路口地图支持较弱（中心线距离>5m或窗口<5m）共{support}帧；仍分入道路类别，并保留逐帧标记。分类使用GT位置确定评估道路段，不输入模型，也不根据预测/误差挑分类。',
 '- 两项误差条均为按scene聚类bootstrap 1,000次的95% percentile CI；重采样后按帧加权。相邻帧不当作独立样本。不同城市不进行同帧配对检验；All与三个道路子集也不是四个独立检验。','',
 '## 实际结果','',tab,'',
 *comparisons,'',
 f'Boston Zero-shot的分组平均L2最高为{rankL}，平均碰撞率最高为{rankC}。应分别描述规划精度与碰撞风险，不能笼统声称某类道路在所有指标上最差。源域参考与Boston各类结果的方向以本表为准；不预设所有道路上都会出现相同退化。',
 '论文图注建议：Scenario-wise planning performance in Singapore (source training-scene reference) and Boston (target validation). The source reference and zero-shot deployment use the same source checkpoint. Average L2 and collision rate follow the project protocol, averaging cumulative 1/2/3-s metrics. Error bars denote 95% scene-cluster bootstrap confidence intervals. Source and target scenes are unpaired; the source reference is not held out.', '',
 '源域柱回答“模型在训练城市这些道路上表现如何”这一描述性问题。由于源域场景见过训练、目标域场景未见且道路/运动构成不同，城市之间的数值差不能单独估计纯粹的distribution-shift effect，也不能证明“普通场景通常不会失败”。适应效果应主要比较Boston同帧三方法。','',
 '## 推理与核验','',
 '- 每个scene按真实timestamp递增，包含尾部无完整GT帧的所有输入；场景边界显式reset Detection/Map instance bank和Motion/Planning instance queue。批处理以独立scene占固定batch slot，group内不更换scene；尾部padding预测丢弃。模型为eval，BN使用固定统计。',
 '- 使用项目原生输入pipeline、extract_feat、head和Planning decoder.select/decode；只跳过推理不用的下一帧图像读取，已核对输入张量与原dataset getter完全相同。没有重建网络或手工修改候选轨迹。',
 f"- GPU worker batch sizes为{[x['batch_size'] for x in checks]}；每worker原生decode与select结果完全相等核对{[x['native_decode_equality_checks'] for x in checks]}次。{len(v['native_update_checks'])}帧直接与原生PlanningMetric.update逐点L2/碰撞核对相等；{v['unfiltered_native_polygon_checks']}次与不使用保守圆筛选的原生碰撞核对相等。",
 f"- 与先前B=1原生时序推理对照{pd['n_calibration_frames']}帧、{pd['n_calibration_scenes']}个scene，出现{pd['selected_mode_mismatches']}帧模式差异。FP16 batch形状与时序query选择存在数值敏感性，不称逐位相等。关键数值分位数见[核对JSON](batch_parity_summary.json)。{fallbacktext}",
 '- 已记录的原始项目源码、权重、标注文件及Boston per_frame_planning.csv的SHA256与评测前manifest核对；原始配置未修改。所有新增/修改文件均位于reviewer_case_study。训练场景参考标签在图例、图下注释、CSV和本报告中均保留。','',
 '## 图与数据','',
 '- [主图PNG](../figures/experiment1_planning.png) / [矢量PDF](../figures/experiment1_planning.pdf) / [SVG](../figures/experiment1_planning.svg)：每种道路形式四根柱；下方大括号区分SG源域参考与Boston目标域。',
 '- [大图数值标注版PDF](../figures/experiment1_planning_annotated.pdf)：便于查阅各柱均值，紧凑主图不堆叠数值标签。',
 '- [按部署方式分组的替代版PDF](../figures/experiment1_planning_by_deployment.pdf)：横轴四种部署设置、颜色为道路形式，两个大括号直接标出Singapore和Boston。',
 '- [四设置论文表](../manuscript_planning_table_with_source.csv)、[长表与CI](combined_domain_planning.csv)、[源域逐帧指标](source_per_frame_planning.csv)、[源域逐帧道路标签](source_scenario_labels.csv)。',
 '- [评测计划/输入manifest](evaluation_plan.json)、[原生指标核验](source_metric_validation.json)、[完整验证](validation_results.json)。',
 '- 先前图保存在`previous_experiment1_planning.png/.pdf`；原Boston三方法论文CSV仍保留。','',
 '## 可复现执行','',
 '```bash','bash reviewer_case_study/scenario_experiments/source_domain_evaluation/run_source_evaluation.sh','```','',
 'GPU评测按完整scene保存且可恢复；已完成scene会核对签名后跳过。只重画图：','',
 '```bash','cd /vepfs-mlp2/c20250505/240906016/jjy/sparsedrive_oel_code\n../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/source_domain_evaluation/plot_source_comparison.py','```','',
 '完整脚本同时生成统计、主图、替代图、报告和输入/结果核验。所有图由CSV实际数值绘制，无人工设定源域柱高度。',''])
 (OUT/'summary.md').write_text(text)
 marker='<!-- SOURCE_DOMAIN_REFERENCE -->';end='<!-- END_SOURCE_DOMAIN_REFERENCE -->';parent=SCENARIO/'summary.md';old=parent.read_text();block='\n'.join([marker,'## 新增：Singapore 源域训练场景参考','',
 '**源域并非独立验证集：源权重已训练过全部383个可用Singapore场景。经用户确认，新增柱明确标为训练场景参考。** 实际推理15,364帧，其中13,066帧有完整未来GT；Boston仍为原3,159帧、94个验证场景。','',tab,'',
 '主图已按科研绘图风格重新生成，包含四设置、源/目标域大括号、两项指标的scene-bootstrap 95%CI和可见的训练场景说明。指标仍为项目定义的Avg。','',
 '[新增完整协议与核验](source_domain_evaluation/summary.md)；[四设置CSV](manuscript_planning_table_with_source.csv)；[主图PDF](figures/experiment1_planning.pdf)；[按部署分组的替代图](figures/experiment1_planning_by_deployment.pdf)。','',
 '源域与Boston不同帧、训练场景参考与验证场景属性不同；不能把二者差值当作纯粹的跨域因果效应。既有三模型解码设置差异仍在完整报告中披露。',end])
 if marker in old:
  left=old.index(marker);right=old.index(end,left)+len(end);old=old[:left]+block+old[right:]
 else:old=old.rstrip()+'\n\n'+block+'\n'
 banner='**新增：四设置 Planning 图与 Singapore 源域实测（训练场景参考）**见[源域对比报告](source_domain_evaluation/summary.md)；[更新主图](figures/experiment1_planning.pdf)。\n\n'
 if banner not in old:
  first=old.find('\n\n');old=old[:first+2]+banner+old[first+2:]
 parent.write_text(old);print('SOURCE REPORT WRITTEN',OUT/'summary.md')


if __name__=='__main__':main()
