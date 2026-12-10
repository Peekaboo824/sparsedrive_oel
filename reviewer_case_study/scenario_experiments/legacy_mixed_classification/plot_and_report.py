#!/usr/bin/env python
"""Paper-ready tables/plots for the three requested experiments only."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import box
from shapely.ops import unary_union
from nuscenes.map_expansion.map_api import NuScenesMap
CASE=Path(__file__).resolve().parents[1];ROOT=CASE.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(CASE));from analyze import load
METHODS=['zeroshot','planning_only','oel'];NAMES=['Zero-shot','Planning-only','OEL-AD'];CATS=['Straight','Curved','Intersection','Turning','Stopped','Low-motion'];COLORS=['#7a8290','#df9344','#258a85']
def readcsv(n):return list(csv.DictReader(open(OUT/n)))
def fmt(x,n=3):
 try:return ('%.'+str(n)+'f')%float(x)
 except (ValueError,TypeError):return 'N/A'
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
 e1=readcsv('experiment1_planning_by_scenario.csv');e2=readcsv('experiment2_consistency_by_scenario.csv');labels=readcsv('scenario_labels.csv');stats=json.loads((OUT/'experiment1_statistics.json').read_text());cs=json.loads((OUT/'experiment2_statistics.json').read_text());protocol=json.loads((OUT/'classification_protocol.json').read_text());case=json.loads((OUT/'experiment3_manifest.json').read_text())
 figdir=OUT/'figures';figdir.mkdir(exist_ok=True);p={(r['scenario'],r['method']):r for r in e1 if r['grouping']=='primary'}
 cats=['All']+CATS;x=np.arange(len(cats));width=.25
 fig,axs=plt.subplots(1,2,figsize=(14,5))
 for mi,(m,name,col) in enumerate(zip(METHODS,NAMES,COLORS)):
  vals=np.array([float(p[(c,m)]['Avg_L2_m']) for c in cats]);lo=np.array([float(p[(c,m)]['Avg_L2_scene_bootstrap_ci_low']) for c in cats]);hi=np.array([float(p[(c,m)]['Avg_L2_scene_bootstrap_ci_high']) for c in cats]);axs[0].bar(x+(mi-1)*width,vals,width,label=name,color=col,yerr=np.stack([np.maximum(0,vals-lo),np.maximum(0,hi-vals)]),capsize=2)
  axs[1].bar(x+(mi-1)*width,[float(p[(c,m)]['Avg_Collision_pct']) for c in cats],width,label=name,color=col)
 for ax in axs:
  ax.set_xticks(x,[c+'\nN='+p[(c,'zeroshot')]['n_frames'] for c in cats],fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend(fontsize=8)
 axs[0].set(ylabel='Avg planning L2 (m)',title='Experiment 1: Avg L2 (95% scene bootstrap CI)');axs[1].set(ylabel='Avg box collision rate (%)',title='Experiment 1: Mean of cumulative 1s / 2s / 3s rates')
 fig.tight_layout();fig.savefig(figdir/'experiment1_planning.png',dpi=180);fig.savefig(figdir/'experiment1_planning.pdf');plt.close(fig)
 c={(r['scenario'],r['method'],r['threshold']):r for r in e2 if r['grouping']=='primary'}
 fig,axs=plt.subplots(2,1,figsize=(11,8),gridspec_kw={'height_ratios':[2,1]})
 for mi,(m,name,col) in enumerate(zip(METHODS,NAMES,COLORS)):
  axs[0].bar(np.arange(6)+(mi-1)*width,[float(c[(cat,m,'0.05')]['agent_mean_consistency_L2']) for cat in CATS],width,color=col,label=name)
 axs[0].set_xticks(np.arange(6),[cat+'\nAgent pairs='+c[(cat,'oel','0.05')]['n_common_gt_agent_pairs'] for cat in CATS],fontsize=9);axs[0].set(ylabel='Mean temporal consistency L2 (m)',title='Experiment 2: Low-confidence diagnostic (score >= 0.05), same GT agents');axs[0].legend();axs[0].grid(axis='y',alpha=.2);axs[0].set_axisbelow(True)
 for q,(th,col) in enumerate([('0.2','#58667b'),('0.05','#8cbbb7')]):axs[1].bar(np.arange(6)+(q-.5)*.35,[float(c[(cat,'oel',th)]['frame_pair_coverage_pct']) for cat in CATS],.35,label='score >= '+th,color=col)
 axs[1].set_xticks(np.arange(6),CATS);axs[1].set(ylabel='Common-frame coverage (%)',title='Coverage relative to eligible adjacent frame pairs');axs[1].legend();axs[1].grid(axis='y',alpha=.2);axs[1].set_axisbelow(True)
 fig.tight_layout();fig.savefig(figdir/'experiment2_consistency.png',dpi=180);fig.savefig(figdir/'experiment2_consistency.pdf');plt.close(fig)
 # Geometry-only sanity examples, selected without model errors.
 infos=sorted(load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'],key=lambda i:i['timestamp']);nmap=NuScenesMap(dataroot=str(ROOT/'data/nuscenes'),map_name='boston-seaport');poly=unary_union([nmap.extract_polygon(r['polygon_token']).buffer(0) for r in nmap.road_segment if r['is_intersection']]);fig,axs=plt.subplots(2,3,figsize=(12,8))
 examples=[]
 for ax,cat in zip(axs.flat,CATS):
  rr=sorted([r for r in labels if r['scenario']==cat],key=lambda r:float(r['GT_max_heading_change_3s_deg']));r=rr[len(rr)//2];j=int(r['dataset_index']);xy=np.array([i['ego2global_translation'][:2] for i in infos[j:j+7]]);origin=xy[0];local=xy-origin;extent=max(20,float(np.abs(local).max())+8);clipped=poly.intersection(box(origin[0]-extent,origin[1]-extent,origin[0]+extent,origin[1]+extent));parts=list(clipped.geoms) if hasattr(clipped,'geoms') else [clipped]
  for part in parts:
   if hasattr(part,'exterior') and not part.is_empty:ax.add_patch(MplPolygon(np.array(part.exterior.coords)-origin,fc='#d8e4ea',ec='#99aabb',alpha=.7))
  ax.plot(local[:,0],local[:,1],'-o',c='#287a57',ms=3,lw=2);ax.scatter(0,0,marker='*',s=90,c='black');ax.set(xlim=(-extent,extent),ylim=(-extent,extent),xlabel='Global x relative to current ego (m)',ylabel='Global y relative to current ego (m)');ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_title(cat+' | heading %.1f deg | travel %.1f m'%(float(r['GT_max_heading_change_3s_deg']),float(r['GT_path_length_3s_m'])),fontsize=9);examples.append(r)
 fig.suptitle('GT/map-only scenario examples; blue regions are map-labelled intersections',fontsize=11);fig.tight_layout();fig.savefig(figdir/'scenario_classification_examples.png',dpi=170);fig.savefig(figdir/'scenario_classification_examples.pdf');plt.close(fig)
 with open(OUT/'scenario_classification_examples.csv','w') as f:w=csv.DictWriter(f,examples[0].keys());w.writeheader();w.writerows(examples)
 # Concise primary manuscript table with all three methods in parallel.
 paper=[]
 for cat in cats:
  row={'scenario':cat,'n_frames':p[(cat,'oel')]['n_frames'],'n_scenes':p[(cat,'oel')]['n_scenes']}
  for m in METHODS:
   row[m+'_Avg_L2_m']=p[(cat,m)]['Avg_L2_m'];row[m+'_Avg_Collision_pct']=p[(cat,m)]['Avg_Collision_pct']
  paper.append(row)
 with open(OUT/'manuscript_planning_table.csv','w') as f:w=csv.DictWriter(f,paper[0].keys());w.writeheader();w.writerows(paper)
 rel=Path(case['figure_pdf']).relative_to(OUT);nativepaths=[]
 alignment=list(csv.DictReader(open(Path(case['figure_pdf']).parent/'native_alignment.csv')))
 for m in METHODS:
  a=next(r for r in alignment if r['method']==m and r['sample_token']==case['sample_token']);b=next(r for r in alignment if r['method']==m and r['sample_token']==case['next_sample_token']);base=rel.parent/'native'/m;nativepaths.append([m,'[当前帧](%s/combine/%04d.jpg)'%(base,int(a['dataset_index'])),'[下一帧](%s/combine/%04d.jpg)'%(base,int(b['dataset_index']))])
 text=['# 三个场景实验：实际结果','',
 '**本报告仅包含用户指定的三项实验：分场景Planning、分场景几何一致性、一个代表案例。全部基于给定三份结果和真实nuScenes GT；未修改源码、权重或原结果。**','',
 '## 共用数据与场景定义','',
 '三模型可靠共同对应3,723帧，按原评估剔除不完整未来GT后保留3,159帧、94个Boston validation场景。所有跨模型对应来自既有独立几何指纹恢复的sample token，不假设数组索引。该验证集是项目自定义Boston 8:2划分。','',
 '- Straight：GT未来六个名义0.5s步的总路程≥3m，真实车身航向最大变化≤10°。','- Curved：路程≥3m，航向变化>10°且<30°。','- Turning：路程≥3m，航向变化≥30°。','- Intersection标签：当前到未来六步的真实Ego全局路径与nuScenes地图road_segment.is_intersection=True的Polygon相交。不是靠scene描述或预测轨迹猜测，也不任意把路口附近都算入。','- Stopped：路程<0.5m；Low-motion：0.5–3m。','',
 '互斥主分类优先级为Stopped→Low-motion→Turning→Intersection→Curved→Straight。因此主表Intersection是移动、非Turning的路口路径，Straight/Curved是路口外对应几何。另保存可重叠的独立标签附表：Intersection与Turning/Curved/Straight可以同时为真，避免丢失交叉语义。这里scenario是帧级未来六步片段，同一scene token可出现多个类别，scene数不能跨组相加。类别均为可复现的操作性定义，不冒称官方nuScenes场景标签。阈值在计算模型分组统计前固定。','',
 '原项目“3秒”定义是未来6个名义0.5秒点；部分真实时间戳有约0.4秒等抖动，Planning保持原六步协议，scenario_labels.csv另记实际未来时长。跨帧一致性继续要求0.4<dt<0.6秒，避免明显时间错配。','',
 '[GT/map分类示例图](figures/scenario_classification_examples.pdf)','',
 '## 实验1：Scenario-based Planning Evaluation','',
 '本报告主表、图、配对统计与案例筛选统一使用原项目planning_eval的avg列。先求1s/2s/3s累计均值：L2_h = mean(e_1,…,e_2h)，再求 **Avg L2 = (L2_1s + L2_2s + L2_3s)/3**；最终对该组相同有效帧平均，单位m。e来自final_planning与增量GT累计后的逐点二维距离。**Avg Collision = (Col_1s + Col_2s + Col_3s)/3**；Col_h为前2h步碰撞标记的均值，主表乘100以百分数表示。此定义按原项目对三个时域等权平均；不能直接用前六点均值替代。','',
 '碰撞使用原项目PlanningMetric：原自车尺寸、朝向估计、0.5m框偏移、未来人工GT障碍物与Polygon相交，并排除同一步GT自车已碰撞的事件。1/2/3s累计指标、3s终点误差和六步任意碰撞帧比例保留在CSV作为补充。未来GT按原get_ann_info获取，不使用预测框当碰撞GT。','',
 table(['场景','帧数','Zero Avg L2(m)','P-only Avg L2(m)','OEL Avg L2(m)','Zero Avg Col%','P-only Avg Col%','OEL Avg Col%'],[[r['scenario'],r['n_frames'],*[fmt(r[m+'_Avg_L2_m']) for m in METHODS],*[fmt(r[m+'_Avg_Collision_pct']) for m in METHODS]] for r in paper]),'',
 '回答 **When does the source model fail?** 按Avg L2，Zero-shot在Low-motion最高（%sm），Straight次之（%sm）；以Avg L2≥2m定义的退化比例，Low-motion为%s%%、Stopped为%s%%。路口外Curved的Avg Collision为%s%%，高于Straight的%s%%；对应六步任意碰撞帧比例分别为%s%%和%s%%。Curved只有85帧，必须结合scene数与CI解释，不能把样本相关性当作普遍道路规律。'%(fmt(p[('Low-motion','zeroshot')]['Avg_L2_m']),fmt(p[('Straight','zeroshot')]['Avg_L2_m']),fmt(p[('Low-motion','zeroshot')]['Avg_L2_failure_ge_2m_pct'],2),fmt(p[('Stopped','zeroshot')]['Avg_L2_failure_ge_2m_pct'],2),fmt(p[('Curved','zeroshot')]['Avg_Collision_pct']),fmt(p[('Straight','zeroshot')]['Avg_Collision_pct']),fmt(p[('Curved','zeroshot')]['any_collision_3s_pct']),fmt(p[('Straight','zeroshot')]['any_collision_3s_pct'])),'',
 'OEL总体Avg L2和Avg Collision均改善，但各场景结果并不一致。Curved的Avg L2由%s变为%sm，尽管Avg Collision降低；Straight的Avg Collision与Zero-shot相同，Intersection和Turning略高。Turning中Zero-shot该批样本未出现碰撞，不能宣称该类碰撞改善。L2与Collision分别报告。'%(fmt(p[('Curved','zeroshot')]['Avg_L2_m']),fmt(p[('Curved','oel')]['Avg_L2_m'])),'',
 '[实验1图](figures/experiment1_planning.pdf)；[主表CSV](manuscript_planning_table.csv)；[完整原始/独立标签统计](experiment1_planning_by_scenario.csv)。L2 CI按scene聚类bootstrap1000次，配对增益也按相同scene重采样。','',
 '## 实验2：Scenario-based Geometric Consistency Evaluation','',
 '采用完全相同的场景标签。对当前及下一帧分别按同类、score阈值、中心<2m一对一greedy关联人工GT；利用GT instance身份连接两帧，并只评价三个模型两帧都有效的共同目标。选最高分Motion模式第一步，将当前预测位置按真实位姿变换到下一帧LiDAR坐标，与下一帧模型检测中心比较。保存L2及实际Evo形式的逐坐标L1，同时保留预测/检测到人工GT的误差；下一帧检测不是人工真值。','',
 '主置信协议score≥0.2只有20个共同Agent样本对、20个帧对：Intersection5、Stopped15，其他主类别无有效共同样本，记N/A而非0。主协议总体一致性L2为Zero-shot 0.186、Planning-only 1.863、OEL 2.483m。覆盖率不足不能宣称其代表全部样本。','',
 '为展示分场景覆盖，另报告**score≥0.05的低置信度诊断**，独立标注，不能当作检测性能恢复：','',
 table(['场景','共同Agent对','共同帧对','Zero一致性L2','P-only一致性L2','OEL一致性L2','Zero配对Avg L2','P-only配对Avg L2','OEL配对Avg L2'],[[cat,c[(cat,'oel','0.05')]['n_common_gt_agent_pairs'],c[(cat,'oel','0.05')]['n_frame_pairs_with_common_agents'],*[fmt(c[(cat,m,'0.05')]['agent_mean_consistency_L2']) for m in METHODS],*[fmt(c[(cat,m,'0.05')]['planning_L2_same_frames']) for m in METHODS]] for cat in ['All']+CATS]),'',
 '回答 **What changes alongside planning improvement?** 现有结果显示规划收益与几何一致性并非在所有类别同步改善。低置信度Turning共同子集中，OEL相对Planning-only一致性L2略降（2.531→2.394m），配对Avg Planning L2也下降（%s→%sm）；其余主类别OEL平均一致性未优于Planning-only。相对Zero-shot，各主类别OEL平均一致性也未显示更优。应报告这一实际结果，不能用个例替代总体。'%(fmt(c[('Turning','planning_only','0.05')]['planning_L2_same_frames']),fmt(c[('Turning','oel','0.05')]['planning_L2_same_frames'])),'',
 '这里一致性以共同Agent样本对平均，Planning使用同一Avg L2定义并以对应共同帧平均，Avg Collision采用同样的时域平均；CSV同时保存帧均一致性、目标数、GT误差和覆盖率。实验1是全部有效帧，不能把它与实验2子集均值当作完全相同分母。相关系数仅描述共变，不作为因果证明。','',
 '[实验2图](figures/experiment2_consistency.pdf)；[完整统计CSV](experiment2_consistency_by_scenario.csv)；[逐Agent数据](per_agent_consistency_with_scenario.csv)。','',
 '## 实验3：Representative Case Study','',
 '筛选标准：统一按Avg L2，Zero-shot Avg L2≥2m，OEL Avg L2≤1m，绝对改善≥1m且相对改善≥50%%，OEL按原协议3秒无碰撞事件；同一相关GT Agent的一致性与下一帧预测GT误差均相对Zero-shot改善≥0.2m。优先行驶/Turning、几何上靠近GT路径的目标，以及同时相对第三组一致性改善。主协议0.2符合%d个；0.05低置信诊断符合%d个，选下列Turning案例。2/1m等数值阈值保持原值，按Avg指标重新筛选；没有为保留案例降低阈值。'%(cs['primary_case_count'],cs['sensitivity_case_count']),'',
 '- Scene：%s；scene token `%s`。'%(case['scene_name'],case['scene_token']),'- Sample token：`%s`；下一帧：`%s`。'%(case['sample_token'],case['next_sample_token']),'- 迁移：Singapore source→Boston；主分类Turning。GT目标是%s，instance index %s。'%(case['GT_class'],case['GT_instance_index']),'- Scene原始描述（描述整个片段，不保证每个事件都在本帧）：%s。'%case['scene_description'],'',
 table(['方法','Avg Planning L2(m)','Avg Col%','跨帧一致性L2','预测到next GT','检测到next GT','Agent ADE/FDE 3s'],[[r['method'],fmt(r['Planning_Avg_L2_m']),fmt(r['Planning_Avg_Collision_pct']),fmt(r['Consistency_L2_m']),fmt(r['Prediction_to_next_GT_m']),fmt(r['Next_detection_to_GT_m']),fmt(r['Agent_ADE_3s_m'])+' / '+fmt(r['Agent_FDE_3s_m'])] for r in case['metrics']]),'',
 '该帧GT自车在3秒内右转，关键车辆同期仅移动约0.392m。Zero-shot对该车辆预测出明显的持续前行，而自车轨迹未跟上GT的转弯进度；OEL的该目标长时域预测误差和自车Planning误差同时下降。该例满足Zero-shot明显轨迹退化、OEL按预定阈值成功，并且同一目标的一致性与预测GT误差相对Zero-shot下降。它只是局部直观例证。Planning-only在本帧Avg Planning L2更低，因此本例不证明OEL每一帧都优于第三组；总体三模型比较见实验1。','',
 '**必须标注低置信度**：OEL关键目标当前/下一帧分数约0.171/0.070，未通过0.2主协议，原生0.3图中可能不显示。分析图据真实输出添加明确标注的低分诊断；没有人工改变轨迹或GT。人工GT核验%d个当前/未来位置点，最大converter与人工标注差异%.5fm。'%(case['manual_future_points_verified'],case['manual_GT_max_discrepancy_m']),'',
 '[代表案例完整PDF](%s) / [PNG](%s)。上排是未修改原生Visualizer的BEV，中排为最终Planning与GT、关键Agent最高分预测与人工GT，下排为下一帧预测点、模型检测中心和人工GT。不同方法的坐标范围及时间跨度一致。'%(rel,rel.with_suffix('.png')),'',
 table(['方法','原生当前图','原生下一帧图'],nativepaths),'',
 '## 复现与核验','',
 '```bash','bash reviewer_case_study/scenario_experiments/run_experiments.sh','```','',
 '仅刷新已有逐帧结果的Avg汇总（不重复碰撞计算）：先运行evaluate_planning.py --refresh-averages，再运行evaluate_consistency.py、render_case.py --reuse-native、plot_and_report.py与validate_experiments.py。--reuse-native复用已生成且源码哈希一致的原生图，更新诊断图上的Avg指标。','',
 '三个原始results.pkl、原配置/权重和项目源码保持不变。新增产物只在scenario_experiments目录；重用既有token身份审计和一致性逐Agent数值。碰撞计算使用数学上保守的外接圆预筛加原Polygon相交，属于精确加速；已与不预筛的原生函数及PlanningMetric.update抽样核对完全一致。','',
 '注意：三模型仍使用用户给定的已有结果；Zero-shot与另外两组的历史重评分配置不完全相同，这一已有实验限制没有通过后处理伪造消除。报告为给定结果的真实场景分解，不额外扩展为完整因果机制结论。','']
 (OUT/'summary.md').write_text('\n'.join(text));print('PLOTS AND REPORT DONE',OUT/'summary.md',flush=True)
if __name__=='__main__':main()
