# L2 / Collision 合并为单图

- 一个绘图区域，All / Straight / Curved / Intersection四组；每组依次Source、Zero-shot、Planning-only、OEL-AD，每方法两根相邻柱，顺序为L2→Collision。
- 同一方法同色系：L2为原深色，Collision为同色加白的浅色；图例和柱下L2/Col标签共同说明指标。
- 左轴：Avg L2（m）；右轴：Avg Collision（%）；最外侧右轴：保留的Native Evo返回值。Native点放在各方法双柱中心，每类别内连接三个Boston模型。
- 原32项Planning均值与CI、12项Native Evo数值均保持原值；没有重跑模型、改指标、重新筛选样本。原Evo统计范围及空匹配零返回的含义保持原[分组说明](summary.md)。
- [新主图PDF](experiment1_planning_combined.pdf) / [PNG](experiment1_planning_combined.png) / [SVG](experiment1_planning_combined.svg)，已同步到../figures/experiment1_planning。
- [数值标注版](experiment1_planning_combined_annotated.pdf)，已同步到../figures/experiment1_planning_annotated。
- [统一Evo道路cohort版](experiment1_planning_combined_consistent_cohort.pdf)，该版Evo All沿用此前统一cohort值，未重新定义。
- 旧双子图备份在previous_two_panel_figures/；[条形坐标与数值](combined_bar_plot_data.csv)、[点线坐标与数值](combined_native_point_data.csv)、[验证结果](combined_plot_validation.json)。
- 复现：在项目根目录运行`../Anaconda/envs/sparsedrive/bin/python reviewer_case_study/scenario_experiments/native_evo_overlay/merge_planning_metrics.py`。
