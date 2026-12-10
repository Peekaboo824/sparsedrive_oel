# 项目原始 visualize.py 可视化结果

本目录由 **tools/visualization/visualize.py 中原始 Visualizer** 生成。实际执行 Visualizer.__init__ → add_vis → BEVRender.render / CamRender.render → combine；各方法原源码均未修改，没有用 AST 提取或替代渲染器。独立调用入口仅负责CPU结果副本、已核验token对应、数据路径迁移和选择8个样本。

每个 combine 图从左到右是：**六相机预测叠加 / 预测 BEV / GT BEV**。三个模型各8套，共24套，均保留原生布局、颜色、车辆图标、图例和绘制选项。comparisons 是把同一token的三张原生combine图纵向拼接，标签位于原图之外；单模型原生图保存在各模型目录。

## 按 token 查看

| Sample token | Zero-shot 原生图 | 第三组原生图 | OEL 原生图 | 三模型拼接 |
| --- | --- | --- | --- | --- |
| `028a3f3a237e469cb099f6d9c8e7f2f4` | [打开](zeroshot/combine/2337.jpg) | [打开](planning_only/combine/2337.jpg) | [打开](oel/combine/2337.jpg) | [JPG](comparisons/028a3f3a237e469cb099f6d9c8e7f2f4.jpg) / [PDF](comparisons/028a3f3a237e469cb099f6d9c8e7f2f4.pdf) |
| `06b8c39139b44645974c4441eb10cbbf` | [打开](zeroshot/combine/1387.jpg) | [打开](planning_only/combine/1387.jpg) | [打开](oel/combine/1387.jpg) | [JPG](comparisons/06b8c39139b44645974c4441eb10cbbf.jpg) / [PDF](comparisons/06b8c39139b44645974c4441eb10cbbf.pdf) |
| `0cd2d88a6ca34d5bbde873505e9043f4` | [打开](zeroshot/combine/1673.jpg) | [打开](planning_only/combine/1673.jpg) | [打开](oel/combine/1673.jpg) | [JPG](comparisons/0cd2d88a6ca34d5bbde873505e9043f4.jpg) / [PDF](comparisons/0cd2d88a6ca34d5bbde873505e9043f4.pdf) |
| `3481dbfd65864925b4a4b2d6b7256d44` | [打开](zeroshot/combine/1706.jpg) | [打开](planning_only/combine/1706.jpg) | [打开](oel/combine/1706.jpg) | [JPG](comparisons/3481dbfd65864925b4a4b2d6b7256d44.jpg) / [PDF](comparisons/3481dbfd65864925b4a4b2d6b7256d44.pdf) |
| `d71fcb840b2e4dfea958cc4a7eb69a6e` | [打开](zeroshot/combine/1189.jpg) | [打开](planning_only/combine/1189.jpg) | [打开](oel/combine/1189.jpg) | [JPG](comparisons/d71fcb840b2e4dfea958cc4a7eb69a6e.jpg) / [PDF](comparisons/d71fcb840b2e4dfea958cc4a7eb69a6e.pdf) |
| `09756a98db224673bfbdc95dc551915a` | [打开](zeroshot/combine/1347.jpg) | [打开](planning_only/combine/1347.jpg) | [打开](oel/combine/1347.jpg) | [JPG](comparisons/09756a98db224673bfbdc95dc551915a.jpg) / [PDF](comparisons/09756a98db224673bfbdc95dc551915a.pdf) |
| `7efe61368c96401e9cba997bddcdc71a` | [打开](zeroshot/combine/2961.jpg) | [打开](planning_only/combine/2961.jpg) | [打开](oel/combine/2961.jpg) | [JPG](comparisons/7efe61368c96401e9cba997bddcdc71a.jpg) / [PDF](comparisons/7efe61368c96401e9cba997bddcdc71a.pdf) |
| `dee909131941447b98da1f253c64c698` | [打开](zeroshot/combine/0001.jpg) | [打开](planning_only/combine/0001.jpg) | [打开](oel/combine/0001.jpg) | [JPG](comparisons/dee909131941447b98da1f253c64c698.jpg) / [PDF](comparisons/dee909131941447b98da1f253c64c698.pdf) |

## 原生显示协议

- Detection 阈值0.3，Map阈值0.3，BEV范围x/y均±40m；所有plot_choices保持原始True。
- BEV绘制GT command下分数最高的3条Planning模式，并绘制Agent最高3模式（6秒）。相机绘制Agent最高分模式及自车final_planning（3秒）。这些都是原代码的既有行为。
- 原有筛选指标按final_planning与3秒Agent轨迹、检测阈值0.2计算。因此原生图的多模式数量、Agent时域及可见框数与原独立分析图不同；没有为对应指标修改原生绘图。
- GT与预测在原生BEV中分开显示，原程序不叠加额外L2/ADE文字。原始GT绘图会把小于0.01m的Ego增量置零，本流程原样保留。
- video.mp4由原始image2video默认参数生成，是8个离散案例的浏览拼接，不是连续驾驶序列。
- 缺失的resources/sdc_car.png与legend.png从工作区已有SparseDrive/resources逐字节复制到独立native_runtime/resources，不生成替代图标；来源与SHA256记录于native_manifest.json。

## 复现

在项目根目录运行：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/run_native_visualization.py
../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/validate_native_visualization.py
```

原始main硬编码0–80帧且没有token/indices参数，因此这里直接调用其原始Visualizer.add_vis(index)，渲染的是真正原生流程。完整原始预测字段均保留，包括300条query、全部轨迹模式、Map输出和历史锚点；未使用独立分析中的裁剪结果。derived CPU结果按identity_audit恢复的token显式对齐到dataset index；没有重新假定三份数组索引对应。

审计文件：native_alignment.csv（token/原结果index/数据集index）、native_call_trace.json（实际原方法调用文件和行号）、native_manifest.json（参数与源文件校验和）、validation_results.json。
