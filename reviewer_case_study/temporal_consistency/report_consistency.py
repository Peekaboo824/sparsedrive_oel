#!/usr/bin/env python
"""Report and validate the actual temporal consistency artifacts."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;CASE=OUT.parent;sys.path.insert(0,str(CASE))
from analyze import ROOT,load,pose,match

def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
 stats=json.loads((OUT/'statistics.json').read_text());rows=list(csv.DictReader(open(OUT/'display_cases.csv')));manifest=json.loads((OUT/'figure_manifest.json').read_text());raw=list(csv.DictReader(open(OUT/'raw_confidence_availability.csv')))
 metrics=list(csv.DictReader(open(OUT/'agent_pair_metrics.csv')));frames=list(csv.DictReader(open(OUT/'frame_pair_metrics.csv')))
 for r in metrics:
  for m in ['zeroshot','planning_only','oel']:
   p=np.array([float(r[m+'_prediction_x']),float(r[m+'_prediction_y'])]);d=np.array([float(r[m+'_next_detection_x']),float(r[m+'_next_detection_y'])]);g=np.array([float(r['next_gt_x']),float(r['next_gt_y'])])
   assert abs(np.linalg.norm(p-d)-float(r[m+'_consistency_L2']))<1e-8
   assert abs(np.abs(p-d).mean()-float(r[m+'_consistency_L1']))<1e-8
   assert abs(np.linalg.norm(p-g)-float(r[m+'_prediction_to_GT']))<1e-8
 for f in manifest['figures']:
  with Image.open(f['png']) as im:im.verify()
  assert Path(f['pdf']).read_bytes().startswith(b'%PDF')
 for p,h in manifest['native_source_sha256_unchanged'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
 # Independently verify the plotted points against the full raw CPU entries and GT.
 infos=load(ROOT/'data/infos/custom_split_boston/nuscenes_boston_infos_val.pkl')['infos'];by={i['token']:i for i in infos}
 align={(r['method'],r['sample_token']):int(r['dataset_index']) for r in csv.DictReader(open(OUT/'native_frame_alignment.csv'))}
 for m in ['zeroshot','planning_only','oel']:
  data=load(OUT/'inputs'/(m+'_aligned_cpu.pkl'))
  for r in rows:
   i=by[r['sample_token']];n=by[r['next_sample_token']];T=np.linalg.inv(pose(n))@pose(i);a=data[align[(m,i['token'])]]['img_bbox'];b=data[align[(m,n['token'])]]['img_bbox']
   a={k:v.numpy() if hasattr(v,'numpy') else v for k,v in a.items()};b={k:v.numpy() if hasattr(v,'numpy') else v for k,v in b.items()}
   cm=match(i,a,float(r['threshold']))[1];nm=match(n,b,float(r['threshold']))[1];pi=cm[int(r['gt_index'])][0];ni=nm[int(r['next_gt_index'])][0];mode=int(a['trajs_score'][pi].argmax());p=(T@np.r_[a['trajs_3d'][pi,mode,0],0,1])[:2]
   assert np.allclose(p,[float(r[m+'_prediction_x']),float(r[m+'_prediction_y'])],atol=1e-7)
   assert np.allclose(b['boxes_3d'][ni,:2],[float(r[m+'_next_detection_x']),float(r[m+'_next_detection_y'])],atol=1e-7)
 native_images=0
 for r in csv.DictReader(open(OUT/'native_frame_alignment.csv')):
  for kind in ['bev_gt','bev_pred','cam_pred','combine']:
   p=OUT/'native'/r['method']/kind/('%04d.jpg'%int(r['dataset_index']))
   with Image.open(p) as im:im.verify()
   native_images+=1
 assert native_images==96
 result={'status':'passed','metric_rows_recomputed':len(metrics),'display_cases_raw_prediction_and_GT_verified':len(rows),'diagnostic_figures_verified':len(manifest['figures']),'native_source_unchanged':True,'native_frame_method_pairs':manifest['native_frames'],'native_images_verified':native_images}
 (OUT/'validation_results.json').write_text(json.dumps(result,indent=2))
 text=['# 跨帧位置一致性：机制展示与真实结果','',
 '**结论：可以展示局部一致性改善与Planning收益同时出现，但本批结果不支持“全局一致性提高，因此Planning提高”的强因果结论。**下列图是真实保存结果；原生BEV直接调用项目tools/visualization/visualize.py的Visualizer.add_vis，未修改源码。一致性三点图是另外绘制的科学诊断面板。','',
 '## 怎么展示','',
 '对同一GT Agent，将时刻t预测的第一个未来点（约0.5秒）通过真实自车位姿变换到t+1的LiDAR坐标系，与t+1检测中心同时绘制。蓝三角是预测点，红方块是下一帧模型检测中心，黑星是下一帧人工GT中心；紫线长度表示一致性残差。图上方保留原始原生BEV和自车Planning 3秒L2。下一帧检测只是模型伪参照，不能称为真实位置。','',
 '`e_cons = || T_(t→t+1) [p_hat_(t+1|t), z=0, 1] - d_hat_(t+1) ||_2`。同时报告预测点到人工GT、下一帧检测到人工GT的误差，避免两个估计都错但一致。实际Evo训练损失是成功匹配目标的逐坐标mean L1；本分析同时保留L1/L2，图用L2米制距离。','',
 '关联依据：当前帧及下一帧均按同类、置信度降序、中心<2m一对一匹配人工GT，跨帧使用相同GT instance index；只比较三个模型在两帧都匹配到的共同目标。没有用不同模型query索引或各自最近邻伪目标作为共同身份。轨迹选择最高分模式，不看GT；trajs_3d已累计并加检测中心，不再cumsum。投影z=0严格沿用get_evo_loss实现。','',
 '## 全体结果与覆盖率','',
 table(['协议阈值','可用相邻帧对','有共同目标的帧对','共同GT-agent样本对','Zero-shot一致性L2','第三组一致性L2','OEL一致性L2'],[[th,s['eligible_adjacent_frame_pairs'],s['frame_pairs_with_common_agents'],s['common_GT_agent_pairs'],'%.3f'%s['zeroshot']['consistency_L2'],'%.3f'%s['planning_only']['consistency_L2'],'%.3f'%s['oel']['consistency_L2']] for th,s in stats.items()]),'',
 '0.2是原定分析协议；0.05只是明确标注的低置信度敏感性诊断，不能当成检测性能恢复。两个阈值的共同集合不同，不能直接跨阈值比较均值。共同目标的三模型平均一致性均未显示OEL优于第三组。遗漏大量未检出的目标会产生条件样本选择偏差，故这些统计也不是对全部Agent的无偏评价。','',
 '逐帧一致性增益（第三组减OEL）与Planning增益的探索性Spearman相关：0.2协议rho=%.3f；0.05协议rho=%.3f。均不是支持性正相关。同一scene内帧高度相关，本报告不据普通逐帧p值进行显著性或因果宣称。'%(stats['0.2']['exploratory_frame_spearman']['rho'],stats['0.05']['exploratory_frame_spearman']['rho']),'',
 '预先明确的局部筛选：几何相关目标、一致性相对第三组改善≥0.2m、预测到GT相对第三组改善≥0.2m、Planning相对第三组及Zero-shot均改善≥0.3m，且下一帧检测到GT误差不能比第三组恶化超过0.2m。0.2协议得到2个Agent样本对（1个scene），但都没有同时在一致性及预测GT误差上超过Zero-shot；0.05诊断得到45个Agent样本对（29个scene），其中4个样本对（3个scene）还同时在一致性及预测GT误差上超过Zero-shot。以下为少量探索性展示，不是全体成功率。','',
 '## 实际图像与数值','']
 byfig={f['sample_token']:f for f in manifest['figures']}
 for r in rows:
  t=r['sample_token'];f=byfig[t];stem=Path(f['png']).name
  text+=['### '+t,'',
  'GT Agent #%s；下一帧token `%s`；阈值%s；GT行为%s。'%(r['instance_index'],r['next_sample_token'],r['threshold'],r['behavior']),'',
  table(['方法','一致性L2(m)','预测到人工GT(m)','下一帧检测到GT(m)','Planning 3s L2(m)','下一帧检测分数'],[[m,'%.3f'%float(r[m+'_consistency_L2']),'%.3f'%float(r[m+'_prediction_to_GT']),'%.3f'%float(r[m+'_next_detection_to_GT']),'%.3f'%float(r[m+'_planning_L2']),'%.3f'%float(r[m+'_next_score'])] for m in ['zeroshot','planning_only','oel']]),'',
  '[一致性图PNG](figures/%s) / [PDF](figures/%s)。'%(stem,Path(f['pdf']).name),'']
  if float(r['oel_consistency_L2'])>=float(r['zeroshot_consistency_L2']):text+=['该例只支持相对第三组的局部改善，OEL一致性仍差于Zero-shot。不能声称三模型之间一致性越好、规划就必然越好。','']
  if float(r['threshold'])<.2:text+=['低置信度诊断：红方块对应的OEL下一帧检测没有达到主协议阈值。原生图仍保留0.3默认阈值，因此原生图上可能不可见；三点图只是披露真实低分输出。','']
  rr=[x for x in raw if x['method']=='oel' and x['sample_token']==r['next_sample_token']]
  if rr:text+=['该下一帧OEL已保存候选的最高原始分类置信度为%.3f；原始分类分数>0.4的已保存候选数为%s。仅检查候选池可用性，不将分类分数数组逐项配对到质量重排后的框。'%(float(rr[0]['raw_cls_max']),rr[0]['saved_raw_cls_count_gt_0p4']),'']
 text+=['## 为什么不能把它叫作训练Evo损失的精确复现','',
 '- results.pkl没有保存attention权重、Planning原始熵门控信息及全部900个query；无法恢复训练时选出的Top-K规划相关目标。',
 '- 保存的相邻帧是普通连续推理结果；训练get_evo_loss中的下一帧来自临时复制head的独立前向，记忆、训练/评估状态与之不同。',
 '- 训练伪目标阈值用原始分类分数>0.4；本分析关联阈值用质量调整后的scores_3d，二者不能混用。原decoder保存的cls_scores没有随质量排序同步重排，因此不用于逐框精确门控。',
 '- 训练使用允许重复目标的最近邻伪关联，本分析用相同人工GT身份与一对一匹配以保证比较公平；这两种协议回答不同问题。',
 '- 最终检查点的评估一致性并不等于训练时的Evo loss下降。局部正例也不能独立证明一致性变化造成Planning变化。','',
 '## 论文中怎样写、还缺什么','',
 '目前可以写：在特定样本中，加入Evo的模型相比同Planning监督对照，具有更小的跨帧位置残差、更小的人工GT预测误差和更好的自车规划。应同时披露低置信度条件和总体统计。','',
 '若要证明机制，应在相同推理解码设置下，对Evo=0与Evo>0进行多随机种子对照；训练与验证记录熵门控数、Top-K目标、伪目标覆盖率、非空损失比例、未加权Evo残差以及人工GT误差；按相同目标和行为分组关联Planning改善。必要时做“保持其他项不变、破坏时序对应/去掉一致性项”的干预。已有lambda=0/0.5对照支持额外约束可能有帮助，但现有全体一致性结果不支持把完整中介因果链写成已验证事实。','',
 '## 复现','',
 '```bash',
 '../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/analyze_consistency.py',
 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/visualize_consistency.py',
 '../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/temporal_consistency/report_consistency.py',
 '```','',
 '文件：agent_pair_metrics.csv、frame_pair_metrics.csv、statistics.json、display_cases.csv、raw_confidence_availability.csv、native_frame_alignment.csv、figures/、native/、validation_results.json。原生native目录按method保存每个前后帧的bev_gt/bev_pred/cam_pred/combine。分析缓存为节省配额进行了gzip无损压缩，analyze.load通过文件头自动识别；解压后SHA256与原缓存一致，原始results.pkl没有修改。','']
 (OUT/'README.md').write_text('\n'.join(text));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
