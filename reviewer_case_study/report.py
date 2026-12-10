#!/usr/bin/env python
"""Generate the Chinese screening report from measured artifacts only."""
import csv,json
import numpy as np
from analyze import OUT,ROOT,PATHS,load

def readcsv(name):return list(csv.DictReader(open(OUT/name)))
def f(r,k,nd=3):
 try:return ('%.'+str(nd)+'f')%float(r[k])
 except (ValueError,KeyError,TypeError):return 'N/A'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(str(v) for v in r)+' |' for r in rows])
def main():
 s=json.loads((OUT/'statistics.json').read_text());data=json.loads((OUT/'dataset_audit.json').read_text());gt=json.loads((OUT/'gt_verification_summary.json').read_text());rows=sorted(readcsv('recommended_cases.csv'),key=lambda r:int(r['gallery_order']));agents=readcsv('agent_metrics.csv');whole=readcsv('detection_whole_set.csv');behavior=readcsv('behavior_stratification.csv')
 infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={i['token']:i for i in infos}
 txt=['# IEEE TMC OEL-AD：真实失败案例筛选与可视化分析','', '**新增跨帧一致性验证：**见 [一致性诊断报告与原生前后帧图](temporal_consistency/README.md)。含4组真实案例、共同GT目标统计及总体负结果；局部低置信度正例不作为完整因果证明。','', '**按后续要求新增的原生可视化：**已直接执行 tools/visualization/visualize.py 的原始 Visualizer，为8个案例、3个模型生成24套原生结果。请优先查看 [原生结果索引](native_visualizations/README.md) 和 [三模型原生拼接图](native_visualizations/comparisons/)。先前 visualizations/ 中的独立分析图保留作为定量标注补充。原生显示阈值0.3、BEV top-3 与分析图不同，详见原生索引。','',
 '**实测结论：三模型可靠共同对应 3,723 帧，其中 3,159 帧具有完整 3 秒 GT；宽筛 144 帧，严格 Planning 初筛 31 帧。局部关键 Agent 预测改善案例只有 1 帧，检测 + 预测 + 规划均显著改善案例为 0。输出 8 个不同场景的展示备选，不能将其表述为 8 个完整因果链成功案例。**','',
 '最有用的 scene-0100 案例呈现“静止前车被预测为前行、自车也错误前行；OEL 的关键前车预测与自车停车规划更接近 GT”。但同帧另一共同目标的预测变差，且整体检测召回明显下降。因此该案例只支持局部相关性，不证明全局 Perception/Prediction 改善或其对 Planning 的因果作用。','',
 '## 1. 输入、实验语义与数据划分','',
 table(['名称','原始结果文件'],[[m,str(p)] for m,p in PATHS.items()]),'',
 '三份 pkl 均为长度 3,727 的 list，每项只有 `img_bbox`，没有 sample token / scene token / timestamp / GT。Detection 为 boxes_3d[300,10]、scores_3d[300]、labels_3d[300]、instance_ids[300]；Motion 为 trajs_3d[300,6,12,2] 与 trajs_score[300,6]；Planning 为 planning[3,6,6,2]、planning_score[3,6]、final_planning[6,2]。另有历史锚点、Map 输出。完整字段见 structure_inspection.json。instance_ids 是模型内跟踪 ID，不能跨模型直接关联。','',
 '检查点内嵌配置与真实 annotation 文件核验：', '',
 table(['划分','样本','场景','位置'],[[k,v['samples'],v['scenes'],', '.join(v['locations'])] for k,v in data.items() if k!='overlaps']),'',
 '源模型训练集全部位于 Singapore，且与 Boston validation token 交集为 0；Boston adaptation train 与 validation token 交集也为 0。Boston validation 是项目自定义 8:2 的 94 个完整场景，不是 nuScenes 官方完整 validation。三个保存配置/推理入口都指向这一 Boston validation。与原始 sample/scene/log 表核验，所有 annotation token、scene、timestamp、location 一致。源检查点的历史 validation 含整个 Boston（18,785 帧，包含此 3,727 帧），因此本次只能确认源训练无 Boston 样本，不能据此声称 Boston 从未用于历史验证/模型选择。','',
 '**第三组实际设置：** source Stage2 checkpoint 初始化、Boston 训练，evo_cfg.loss_weight=0.0；实际训练日志包含 Map GT 损失与 Ego Planning GT 损失，没有 Detection GT / Motion GT / Dense Depth 损失。OEL 对应 evo_cfg.loss_weight=0.5，保留同类 Map/Planning 监督并增加 Evo。保存配置仅此 loss_weight 一处差异。参数逐项哈希比较显示第三组 backbone、neck、detection head 和 motion/planning head 均相对 source 发生变化；它并非冻结感知/预测、只更新规划头。本文图中用 “Planning + Map adaptation (Evo=0)” 表示，CSV 保留 planning_only 作为用户给定别名。GT 目标关联也会被 Motion loss 计算使用，即便损失未汇入优化；不能称为完全不读取 Detection/Motion GT。','',
 '**解码混杂：** Zero-shot 推理入口使用 sparsedrive_small_stage2_zeroshot_rescore_fixed.py，correct_ego_box_offset=True；OEL/第三组保存配置未设置此项，默认 False（旧碰撞重评分）。三个模型都使用 final_planning，未替换轨迹。本次分析保持给定结果，不能把差异全部归因于 adaptation；正式消融应统一重评分设置重新推理。历史实验当时执行代码未完整快照，训练日志优先于当前已修改代码的注释。','',
 '## 2. 样本身份、GT、坐标与指标','',
 '不按三份数组相同下标假设帧对应。利用 ego_anchor_queue 中历史非训练自车锚点的位置和朝向，依据 annotation 的 lidar2ego、ego2global 位姿，逐帧复现原 anchor_projection 的 float32 投影，形成最多 3 帧历史几何指纹；在全部 GT 帧中最近邻检索，并要求唯一匹配。阈值为最近距离 < 1e-4、次近距离 > max(20×最近距离, 1e-5)。距离混合位置与 sin/cos 朝向的数值残差，不是纯米制误差。最大通过残差 %.8f。最终恢复 token 后对三模型作 token join。完整最近/次近残差、GT index、原始 result index 均保存在 identity_audit.csv；没有用预测框接近 GT 或 Planning 误差反推身份。'%s['identity']['oel']['geometry_max_error'],'',
 table(['模型','总条目','独立几何唯一识别','无历史可识别'],[[m,v['total'],v['unique_matched'],v['status_counts'].get('no_geometric_history',0)] for m,v in s['identity'].items()]),'',
 'OEL/第三组无法识别的原始 result index 为 0、1031、1864、2813；Zero-shot 为 0。它们是没有历史几何的条目，未用下标补 token。三者共同可靠识别 3,723 帧；564 帧未来 GT 不完整，按原 planning_eval 整帧剔除，保留 3,159 帧。故“同一 Boston validation”的结论来自保存配置、nuScenes metadata 和 3,723 帧独立几何核验；不能声称剩余 4 帧已有逐 token 证明。所有结果分布使用这一共同有效集，不将少量未匹配帧伪装成已验证。','',
 'GT 从 custom_split_boston annotation 的人工标注派生字段取得。Detection GT 按 dataset 默认 num_lidar_pts>0 过滤；Motion GT 为原始 nuScenes annotation 未来中心派生的增量位移。原 converter 中 Ego GT 同样是增量位移。坐标均为当前帧 LiDAR 坐标系，单位米；0.5 秒一个点，Ego 6 点=3 秒、Motion 12 点=6 秒。本次统一 Agent 前 6 点=3 秒，不跨时间坐标系直接比较。GT 作一次 cumsum；final_planning 已累计，trajs_3d 已在 Motion decoder 内 cumsum 并加检测中心，不能再次累计。','',
 '本脚本通过 AST 读取原 PlanningMetric.compute_L2 原函数计算每个时间点二维 L2；其原实现对 x 同时取反不影响 L2，因此与直接原坐标差完全等价。本报告主 L2=前六点平均；1/2/3 秒列分别为前 2/4/6 点平均，endpoint_* 列另给相应末端误差。official_avg_*=(1s累计平均+2s累计平均+3s累计平均)/3，与项目最终汇总指标一致，但不同于单独的3秒平均。只做离线几何 L2 分析，未重新计算碰撞率、闭环成功率或安全结论。','',
 '对 8 个展示案例进一步读取原始 nuScenes sample_annotation.json：验证 %d 个当前 GT agent、%d 个未来位置点，当前中心最大差异 %.3g m，未来点最大差异 %.5f m。此细微未来差异来自 converter 的二维轨迹/姿态处理；报告指标严格使用项目 converter GT。不是模型伪标签。详见 gt_manual_annotation_verification.csv。'%(gt['gt_agents_verified'],gt['future_points_verified'],gt['max_current_center_discrepancy_m'],gt['max_future_discrepancy_m']),'',
 '## 3. 全部共同有效样本的 Planning 分布与筛选','',
 table(['模型','n','3s L2均值','中位数','P80','P90','P95','原协议official_avg'],[[m,v['n'],'%.4f'%v['mean'],'%.4f'%v['quantiles']['0.5'],'%.4f'%v['quantiles']['0.8'],'%.4f'%v['quantiles']['0.9'],'%.4f'%v['quantiles']['0.95'],'%.4f'%v['official_avg']] for m,v in s['distribution'].items()]),'',
 '初始宽筛：Zero-shot ≥ P80=%.6f m，OEL ≤ P30=%.6f m，改善≥1 m、相对改善≥50%%，得到 144 帧，全部保留于 planning_broad_screen.csv。为突出明显失败并形成可逐例核查的候选集，采用更严格的 Zero-shot ≥ P90=%.6f m、OEL ≤ P30、绝对改善≥3 m、相对改善≥50%%，得到 **31 帧、8 个场景**。这是依据已观察分布进行的探索性选择，不是预注册的无偏假设检验，也没有为凑正例而放宽标准。完整阈值网格见 planning_threshold_sensitivity.csv。'%(s['distribution']['zeroshot']['quantiles']['0.8'],s['thresholds']['oel_max_q30'],s['thresholds']['zeroshot_min_q90']),'',
 '最终八个场景均以停车/近停车 GT 为主，不能将这些案例外推到所有道路类型、转弯或所有跨城失败机制。GT 轨迹总长<0.5 m定义stationary，0.5–3 m定义creeping，其余moving。分组不是交通语义标注；scene description 描述整个片段，并不保证列出的每个事件都出现在选中帧。','',
 table(['GT行为','样本','Zero-shot L2','第三组 L2','OEL L2','OEL优于Zero比例'],[[r['behavior'],r['n'],f(r,'mean_L2_zeroshot'),f(r,'mean_L2_planning_only'),f(r,'mean_L2_oel'),'%.1f%%'%(100*float(r['oel_better_fraction']))] for r in behavior]),'',
 '## 4. Detection / Prediction 协议与真实限制','',
 '主置信度阈值 0.2 来自保存配置 motion_threshhold=0.2（现有 BEV 默认 0.3，本文图统一显式使用0.2）。按 nuScenes 的置信度降序、同类、最近二维中心<2 m、一对一 greedy 关联，同一 GT annotation/instance index 贯穿三个模型。类别严格使用保存配置的 class_names，不按 query index 或不同模型的 instance_ids 匹配。GT 使用 dataset 的 LiDAR点>0，再统一使用类别范围（车辆50m，自行车/摩托/行人40m，barrier/cone30m）；范围按当前 LiDAR 中心距离算，是明确的 case-study 诊断，并非完整 nuScenes AP。没有实现官方额外的 bike-rack 等过滤，不将结果冒称官方 mAP/mATE。','',
 'Agent 主指标为最高 trajs_score 模式的 ADE/FDE；模式选择不看 GT。另存 minADE/minFDE（各自 oracle 最小值，可能对应不同模式），不将 oracle 指标冒充部署模式性能。只评价未来前6点全部有效且非 barrier/cone 的目标，记录各模型独立匹配数、共同匹配数、共同有效轨迹数与相同GT集合上的误差。aligned_ADE 将起点平移到GT中心，仅诊断运动位移误差，不能替代包含检测误差的实际预测。几何相关性定义：未来同步最近自车距离≤15m，或到GT自车路径距离≤8m；只是可审计的邻近代理，不是网络attention/因果证明。','',
 '二筛规则：相关共同GT目标 Zero-shot top1 ADE≥1m、OEL ADE绝对改善≥0.5m且相对改善≥30%，或30m内漏检被OEL恢复；更强的联合证据还要求同目标检测中心改善≥0.3m且aligned_ADE改善≥0.3m。31候选中二筛通过 **1帧**，强联合通过 **0帧**。只有6条GT-agent帧轨迹能在Zero-shot/OEL中同时匹配且有完整未来，这6条也都在第三组匹配成功；共36个时间点/模型。其余候选不通过时不赋予漏检目标虚构的ADE。','',
 table(['模型','阈值','GT总数','匹配TP','预测数','微平均Recall','条件中心误差','无预测帧数'],[[r['method'],r['score_threshold'],r['gt_count'],r['matches'],r['predictions'],f(r,'micro_recall'),f(r,'conditional_mean_center_error_m'),r['empty_prediction_frames']] for r in whole if float(r['score_threshold'])==.2]),'',
 '上述全体共同有效帧的匹配诊断表明，较好的 Ego Planning 没有自动带来较好的 Perception。0.05/0.1/0.2/0.3完整阈值结果见 detection_whole_set.csv。低置信度框仍保留于独立缓存用于敏感性分析，没有删除不利结果。条件中心误差仅对检出目标取均值，目标数变化时不可单独据此判断模型更好；公平共同集合指标另见ranking CSV。','',
 '## 5. 八个不同场景的展示备选','',
 table(['编号/scene','Sample token','Zero-shot L2','第三组 L2','OEL L2','改善','证据'],[[r['gallery_order']+' / '+json.loads((OUT/'visualizations'/r['sample_token']/'case_metadata.json').read_text())['scene_name'],r['sample_token'],f(r,'L2_zeroshot'),f(r,'L2_planning_only'),f(r,'L2_oel'),f(r,'L2_improvement'),'单个关键目标预测改善；整体不改善' if r['secondary_pass']=='True' else '仅规划改善'] for r in rows]),'']
 for r in rows:
  token=r['sample_token'];i=by[token];meta=json.loads((OUT/'visualizations'/token/'case_metadata.json').read_text());d='visualizations/'+token;travel=float(np.linalg.norm(i['gt_ego_fut_trajs'],axis=1).sum());pred={m:load(OUT/(m+'_compact_v3.pkl'))['samples'][token]['final_planning'][-1].tolist() for m in PATHS}
  txt+=['### 案例 %s：%s'%(r['gallery_order'],meta['scene_name']),'',
   '- Scene token：`%s`；Sample token：`%s`；timestamp：`%s`。'%(i['scene_token'],token,i['timestamp']),
   '- 迁移：Singapore source → Boston-seaport，自定义Boston validation。原始scene描述：%s。'%meta['description'],
   '- 本帧可验证行为：command=%s，GT自车3秒轨迹总长 %.4f m；这是停车/近停车案例。'% (r['command'],travel),
   '- Planning（Zero-shot / 第三组 / OEL，m）：3秒平均 **%s / %s / %s**；1秒平均 %s / %s / %s；2秒平均 %s / %s / %s；3秒末端 %s / %s / %s。'%(f(r,'L2_zeroshot'),f(r,'L2_planning_only'),f(r,'L2_oel'),f(r,'L2_zeroshot_1s'),f(r,'L2_planning_only_1s'),f(r,'L2_oel_1s'),f(r,'L2_zeroshot_2s'),f(r,'L2_planning_only_2s'),f(r,'L2_oel_2s'),f(r,'endpoint_zeroshot_3s'),f(r,'endpoint_planning_only_3s'),f(r,'endpoint_oel_3s')),
   '- 绝对改善 %s m，相对改善 %.2f%%。GT中心关联：%s / %s / %s（GT=%s）；三模型共同有效Agent轨迹数 %s。'%(f(r,'L2_improvement'),100*float(r['Relative_improvement']),r['det_matches_zeroshot'],r['det_matches_planning_only'],r['det_matches_oel'],r['detection_gt_count'],r['motion_common_three_count']),
   '- 真实轨迹3秒终点（当前LiDAR坐标[m]）：GT %s；Zero-shot %s；第三组 %s；OEL %s。'%(np.round(i['gt_ego_fut_trajs'].sum(0),4).tolist(),[round(x,3) for x in pred['zeroshot']],[round(x,3) for x in pred['planning_only']],[round(x,3) for x in pred['oel']])]
  if r['secondary_pass']=='True':
   txt+=['- 关键前方 car：GT instance index=%s，当前距离 %s m，未来GT静止；top1 ADE=%s / %s / %s m，FDE=%s / %s / %s m；aligned_ADE=%s / %s / %s m。检测中心误差=%s / %s / %s m，OEL对这个目标检测定位并未改善。'%(r['key_instance_index'],f(r,'key_distance_now'),f(r,'key_zeroshot_ADE'),f(r,'key_planning_only_ADE'),f(r,'key_oel_ADE'),f(r,'key_zeroshot_FDE'),f(r,'key_planning_only_FDE'),f(r,'key_oel_FDE'),f(r,'key_zeroshot_aligned_ADE'),f(r,'key_planning_only_aligned_ADE'),f(r,'key_oel_aligned_ADE'),f(r,'key_zeroshot_center'),f(r,'key_planning_only_center'),f(r,'key_oel_center')),
   '- 同帧反例：另一共同GT car #6157 的 ADE=0.101 / 5.187 / 7.157 m。两个共同Agent平均ADE=%s / %s / %s m，OEL整体比Zero-shot更差。不能把挑选出的关键目标改善写成全场Agent预测改善。控制目标单独图见 comparison_control_agent_6157.png/pdf。'%(f(r,'common_ADE_zeroshot'),f(r,'common_ADE_planning_only'),f(r,'common_ADE_oel')),
   '- 失败现象：Zero-shot把静止前车预测为持续前行，自车规划也继续前行。OEL降低该前车的错误运动预测并更接近停车GT。相机可见前车与右侧重型施工车辆；这里只按图像确认存在，不推断遮挡导致错误。',
   '- 论文适用性：**最值得优先采用，但必须附带上述反例与召回限制。**可说明特定停等情形下局部预测与规划共同改善；不支持检测提升、全场预测提升或直接因果结论。']
  else:
   txt+=['- Perception/Prediction：没有满足改善阈值的共同相关目标；缺失的ADE/FDE记为N/A。OEL较少的检出数不能作为“环境更简单”或“感知更正确”的证据。',
   '- 失败现象：GT近乎停车，Zero-shot未来规划明显离开GT；OEL输出更接近停车状态。这里只能描述轨迹几何偏差，不能断言由某个漏检或预测错误造成。']
   if float(r['L2_planning_only_minus_oel'])<0:
    txt+=['- 论文适用性：**反例/对照优先**。第三组 L2 比 OEL 略低，说明该帧的停车改善并非OEL独有，不宜作为OEL优于Planning-only的正例。']
   else:txt+=['- 论文适用性：可作**仅规划改善**的备选图；无法支撑Perception/Prediction→Planning完整链条，不建议单独用它解释机制。']
  txt+=['- 对比图：[PNG](%s/comparison.png)、[PDF](%s/comparison.pdf)、[全景BEV](%s/comparison_full.png)、[六相机](%s/camera_mosaic.jpg)、[原始前相机](%s/front_camera_original.jpg)、[连续帧GIF](%s/sequence.gif)。'%(d,d,d,d,d,d),'']
 txt+=['## 6. 对 Reviewer 1 的可支持表述','',
 '最有针对性的是 scene-0100：可以回答 source model 在“前车与自车停等、却预测继续前行”的具体条件下发生了什么，并给出两种适应方式的真实量化比较。scene-0226 展示最大的规划改善，scene-0233/scene-0234 可作不同场景的规划备选；scene-0066 是第三组已能改善的对照。上述场景不能证明跨城分布变化就是个例错误的因果来源；本次没有同道路跨域配对、干预实验或attention归因。','',
 '可供 Section VI-D 使用的保守英文段落（应结合原论文命名与图号调整）：','',
 '> In a Boston stop-and-wait scene, the Singapore-trained source model predicts forward motion for a stationary lead vehicle and also produces an advancing ego trajectory. OEL-AD reduces the ego 3-s mean L2 error from 3.201 m to 0.051 m, compared with 4.904 m for adaptation using planning and map supervision without the Evo loss. For the same matched lead vehicle, top-1 ADE/FDE decreases from 4.368/7.858 m to 1.519/2.368 m. This illustrates a localized association between improved motion prediction and planning. It does not establish a causal mechanism or scene-wide perception improvement: detection matches decrease from 19/38 to 2/38, and the mean ADE over the two agents matched by all methods increases from 2.234 m to 4.338 m.','',
 '不应写成“跨区域shift导致perception/prediction错误，OEL修复所有模块并因此恢复规划”。本批实验只能给出局部预测与规划改善的例证，检测诊断反而提示退化；还存在规划重评分不一致。若修改稿的核心主张必须依赖完整链条，需要在统一解码设置下重新推理或使用另外确实改善感知的实验，不能通过本次可视化筛选制造该结论。','',
 '## 7. 可复现运行与文件','',
 '所有新文件仅位于 reviewer_case_study；没有修改原始代码、配置、权重、pkl，也没有将本工作接入训练/推理入口。原项目原本存在的未提交改动记录于 git_status_at_audit.txt。复用原有代码是只读 AST 提取 PlanningMetric.compute_L2、BEVRender.draw_map_gt 与 box3d_to_corners；上述独立分析图不导入/注册项目训练插件；新增原生流程则直接导入并执行原始Visualizer及其BEV/Cam渲染器，源码保持不变。轨迹直接来自给定输出，无平滑、人工校正或二次积分。GT、预测、坐标窗[-18,18]×[-18,25]m及3秒时域在三模型间一致；另附±45m全景。绿色自车GT、橙色自车预测、灰虚线GT框、蓝色预测框、青色Agent GT、洋红关键Agent top1。','',
 '从项目根目录运行：','',
 '```bash','bash reviewer_case_study/run_analysis.sh','```','',
 'Python环境：../Anaconda/envs/sparsedrive/bin/python（torch1.13.0+cu116 / numpy / scipy / pyquaternion / matplotlib / Pillow）。不需要CUDA推理；CPUUnpickler对原保存CUDA:2/3张量显式map_location=cpu。缓存记录原结果/GT大小与mtime，审计清单额外保存SHA256；若要完整重建独立缓存，可手动移走 reviewer_case_study/*_compact_v3.pkl 后重跑。','',
 '主要输出：planning_candidates.csv（严格31帧）、planning_broad_screen.csv（宽筛144帧）、case_study_ranking.csv、agent_metrics.csv、recommended_cases.csv（8个展示备选，含证据标签）、planning_all_matched.csv、behavior_stratification.csv、detection_whole_set.csv、identity_audit.csv、input_manifest.json、visualizations/。每个案例有独立camera来源与连续帧token清单。阈值敏感性、反例和无法匹配数量均保留，未为凑5–10个成功案例而隐藏负结果。','']
 (OUT/'summary.md').write_text('\n'.join(txt))
 print('Wrote',OUT/'summary.md',flush=True)
if __name__=='__main__':main()
