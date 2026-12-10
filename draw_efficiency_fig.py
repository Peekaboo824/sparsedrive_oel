# import matplotlib.pyplot as plt
# import numpy as np
#
# # ================= 专为 IEEE 缩放优化的学术风格配置 =================
# plt.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["Times New Roman"],
#     "font.size": 24,  # 全局基础字号大幅提升
#     "axes.titlesize": 28,  # 子图标题加大 (1.0s, 2.0s等)
#     "axes.labelsize": 24,  # X轴/Y轴名称加大
#     "xtick.labelsize": 20,  # X轴刻度数字
#     "ytick.labelsize": 20,  # Y轴刻度数字
#     "legend.fontsize": 26,  # 全局图例字号加大
#     "axes.linewidth": 2.5,  # 坐标轴边框加粗
#     "xtick.major.width": 2.0,  # 刻度线加粗
#     "ytick.major.width": 2.0
# })
#
# # ================= 数据比例 =================
# splits = np.array([
#     0.1, 0.2, 0.3, 0.4, 0.5,
#     0.6, 0.7, 0.8, 0.9
# ])
#
# # ================= 纯训练耗时，单位：秒 =================
# # 顺序分别对应 10%、20%、...、90% 的训练数据比例
# e2e_training_time = np.array([
#     2525,   # E2E 1:9
#     5064,   # E2E 2:8
#     7573,   # E2E 3:7
#     9855,   # E2E 4:6
#     12717,  # E2E 5:5
#     14989,  # E2E 6:4
#     17398,  # E2E 7:3
#     20287,  # E2E 8:2
#     21891   # E2E 9:1
# ], dtype=float)
#
# oel_training_time = np.array([
#     2589,   # OEL 1:9
#     4925,   # OEL 2:8
#     7633,   # OEL 3:7
#     9884,   # OEL 4:6
#     12346,  # OEL 5:5
#     14897,  # OEL 6:4
#     17651,  # OEL 7:3
#     19955,  # OEL 8:2
#     22169   # OEL 9:1
# ], dtype=float)
#
# # ================= 性能数据 =================
# e2e_l2 = {
#     '1.0s': np.array([
#         0.5401, 0.3800, 0.3541, 0.3664, 0.3150,
#         0.2877, 0.3012, 0.3235, 0.2816
#     ]),
#     '2.0s': np.array([
#         1.0772, 0.7490, 0.7107, 0.7451, 0.6480,
#         0.6033, 0.6092, 0.6573, 0.5841
#     ]),
#     '3.0s': np.array([
#         1.6739, 1.1795, 1.1240, 1.1852, 1.0747,
#         1.0227, 1.0292, 1.1059, 0.9786
#     ]),
#     'avg': np.array([
#         1.0971, 0.7695, 0.7296, 0.7656, 0.6792,
#         0.6379, 0.6465, 0.6956, 0.6148
#     ])
# }
#
# oel_l2 = {
#     '1.0s': np.array([
#         0.3117, 0.3168, 0.2831, 0.2858, 0.2764,
#         0.2765, 0.2676, 0.2848, 0.2675
#     ]),
#     '2.0s': np.array([
#         0.6033, 0.6046, 0.5519, 0.5543, 0.5367,
#         0.5372, 0.5186, 0.5475, 0.5160
#     ]),
#     '3.0s': np.array([
#         0.9842, 0.9899, 0.9158, 0.9160, 0.8776,
#         0.8737, 0.8543, 0.8942, 0.8415
#     ]),
#     'avg': np.array([
#         0.6331, 0.6371, 0.5836, 0.5854, 0.5636,
#         0.5625, 0.5468, 0.5755, 0.5417
#     ])
# }
#
# e2e_cr = {
#     '1.0s': np.array([
#         0.375, 0.098, 0.125, 0.121, 0.053,
#         0.038, 0.063, 0.032, 0.089
#     ]),
#     '2.0s': np.array([
#         0.895, 0.219, 0.150, 0.301, 0.180,
#         0.158, 0.138, 0.316, 0.236
#     ]),
#     '3.0s': np.array([
#         1.834, 0.511, 0.474, 0.547, 0.334,
#         0.506, 0.258, 0.885, 0.514
#     ]),
#     'avg': np.array([
#         1.035, 0.276, 0.250, 0.323, 0.189,
#         0.234, 0.153, 0.411, 0.280
#     ])
# }
#
# oel_cr = {
#     '1.0s': np.array([
#         0.045, 0.021, 0.032, 0.021, 0.021,
#         0.000, 0.021, 0.000, 0.021
#     ]),
#     '2.0s': np.array([
#         0.201, 0.213, 0.117, 0.191, 0.138,
#         0.138, 0.170, 0.119, 0.138
#     ]),
#     '3.0s': np.array([
#         0.382, 0.441, 0.370, 0.483, 0.404,
#         0.301, 0.415, 0.395, 0.378
#     ]),
#     'avg': np.array([
#         0.209, 0.225, 0.173, 0.232, 0.188,
#         0.146, 0.202, 0.171, 0.179
#     ])
# }
#
#
# def calc_ett(targets, errors, training_times):
#     """
#     计算 Equivalent Training Time。
#
#     对每个目标性能阈值 t，寻找第一个满足 errors <= t 的数据比例，
#     然后返回该数据比例对应的实测纯训练耗时。
#     """
#     etts = []
#
#     for t in targets:
#         valid_indices = np.where(errors <= t)[0]
#
#         if len(valid_indices) > 0:
#             first_valid_index = valid_indices[0]
#             etts.append(training_times[first_valid_index])
#         else:
#             etts.append(np.nan)
#
#     return np.array(etts, dtype=float)
#
#
# def calc_tem(ett_base, ett_ours):
#     """
#     TEM = ETT_baseline / ETT_ours
#     """
#     return np.divide(
#         ett_base,
#         ett_ours,
#         out=np.full_like(ett_base, np.nan, dtype=float),
#         where=np.isfinite(ett_base) & np.isfinite(ett_ours)
#     )
#
#
# # 稍微增高画布，给巨型图例和标题留足空间
# fig, axes = plt.subplots(2, 4, figsize=(24, 12))
#
# horizons = ['1.0s', '2.0s', '3.0s', 'avg']
#
# lines_for_legend = []
# labels_for_legend = []
#
# # ETT 使用秒作为单位
# ett_y_min = -1000
# ett_y_max = 23000
#
# for col, horizon in enumerate(horizons):
#
#     # ================= 第一行：L2 Error =================
#     ax1 = axes[0, col]
#
#     max_val = max(
#         np.max(e2e_l2[horizon]),
#         np.max(oel_l2[horizon])
#     ) * 0.8
#
#     min_val = min(
#         np.min(e2e_l2[horizon]),
#         np.min(oel_l2[horizon])
#     ) * 1.05
#
#     # 与原 EDR 图使用完全相同的目标阈值
#     targets_l2 = np.linspace(max_val, min_val, 200)
#
#     # 计算达到相同目标性能所需要的训练时间
#     ett_base_l2 = calc_ett(
#         targets_l2,
#         e2e_l2[horizon],
#         e2e_training_time
#     )
#
#     ett_oel_l2 = calc_ett(
#         targets_l2,
#         oel_l2[horizon],
#         oel_training_time
#     )
#
#     # 时间效率倍数
#     tem_l2 = calc_tem(
#         ett_base_l2,
#         ett_oel_l2
#     )
#
#     # 线条粗细、颜色和风格均保持不变
#     l1, = ax1.plot(
#         targets_l2,
#         ett_base_l2,
#         '--',
#         color='#2c7bb6',
#         linewidth=4.0,
#         drawstyle='steps-post'
#     )
#
#     l2, = ax1.plot(
#         targets_l2,
#         ett_oel_l2,
#         '-',
#         color='#d7191c',
#         linewidth=4.0,
#         drawstyle='steps-post'
#     )
#
#     ax1.set_title(
#         f'L2 Error @ {horizon}',
#         fontweight='bold',
#         pad=15
#     )
#
#     ax1.set_xlabel(
#         r'Target $\epsilon_{tgt}$ (m) $\rightarrow$ Stricter'
#     )
#
#     ax1.invert_xaxis()
#     ax1.grid(True, linestyle='--', alpha=0.4)
#     ax1.set_ylim(ett_y_min, ett_y_max)
#
#     # 右侧 TEM 坐标轴
#     ax1_tem = ax1.twinx()
#
#     l3, = ax1_tem.plot(
#         targets_l2,
#         tem_l2,
#         ':',
#         color='#1a9641',
#         linewidth=5.0,
#         drawstyle='steps-post'
#     )
#
#     ax1_tem.set_ylim(0, 10)
#
#     if col == 0:
#         ax1.set_ylabel(
#             'Equivalent Training Time (ETT, s) $\\downarrow$',
#             fontweight='bold'
#         )
#
#         lines_for_legend.extend([l1, l2, l3])
#
#         labels_for_legend.extend([
#             'ETT (Baseline E2E)   ',
#             'ETT (Ours)   ',
#             'TEM (Time Efficiency Multiplier)'
#         ])
#
#     if col == 3:
#         ax1_tem.set_ylabel(
#             'TEM Multiplier $\\uparrow$',
#             color='#1a9641',
#             fontweight='bold'
#         )
#     else:
#         ax1_tem.set_yticklabels([])
#
#     # ================= 第二行：Collision Rate =================
#     ax2 = axes[1, col]
#
#     max_val_cr = max(
#         np.max(e2e_cr[horizon]),
#         np.max(oel_cr[horizon])
#     ) * 0.8
#
#     min_val_cr = min(
#         np.min(e2e_cr[horizon]),
#         np.min(oel_cr[horizon])
#     ) * 1.05
#
#     # 与原 EDR 图使用完全相同的目标阈值
#     targets_cr = np.linspace(
#         max_val_cr,
#         min_val_cr,
#         200
#     )
#
#     # 计算达到相同碰撞率阈值所需要的训练时间
#     ett_base_cr = calc_ett(
#         targets_cr,
#         e2e_cr[horizon],
#         e2e_training_time
#     )
#
#     ett_oel_cr = calc_ett(
#         targets_cr,
#         oel_cr[horizon],
#         oel_training_time
#     )
#
#     # 时间效率倍数
#     tem_cr = calc_tem(
#         ett_base_cr,
#         ett_oel_cr
#     )
#
#     ax2.plot(
#         targets_cr,
#         ett_base_cr,
#         '--',
#         color='#2c7bb6',
#         linewidth=4.0,
#         drawstyle='steps-post'
#     )
#
#     ax2.plot(
#         targets_cr,
#         ett_oel_cr,
#         '-',
#         color='#d7191c',
#         linewidth=4.0,
#         drawstyle='steps-post'
#     )
#
#     ax2.set_title(
#         f'Collision Rate @ {horizon}',
#         fontweight='bold',
#         pad=15
#     )
#
#     ax2.set_xlabel(
#         r'Target $\epsilon_{tgt}$ (%) $\rightarrow$ Stricter'
#     )
#
#     ax2.invert_xaxis()
#     ax2.grid(True, linestyle='--', alpha=0.4)
#     ax2.set_ylim(ett_y_min, ett_y_max)
#
#     # 右侧 TEM 坐标轴
#     ax2_tem = ax2.twinx()
#
#     ax2_tem.plot(
#         targets_cr,
#         tem_cr,
#         ':',
#         color='#1a9641',
#         linewidth=5.0,
#         drawstyle='steps-post'
#     )
#
#     ax2_tem.set_ylim(0, 10)
#
#     if col == 0:
#         ax2.set_ylabel(
#             'Equivalent Training Time (ETT, s) $\\downarrow$',
#             fontweight='bold'
#         )
#
#     if col == 3:
#         ax2_tem.set_ylabel(
#             'TEM Multiplier $\\uparrow$',
#             color='#1a9641',
#             fontweight='bold'
#         )
#     else:
#         ax2_tem.set_yticklabels([])
#
#
# # ================= 添加超大全局图例 =================
# fig.legend(
#     lines_for_legend,
#     labels_for_legend,
#     loc='upper center',
#     bbox_to_anchor=(0.5, 0.98),
#     ncol=3,
#     frameon=True,
#     fontsize=28,
#     edgecolor='gray'
# )
#
# # 调整布局，保持原图配置
# plt.tight_layout(
#     rect=[0, 0, 1, 0.88],
#     h_pad=2.0,
#     w_pad=1.5
# )
#
# plt.savefig(
#     'ett_tem_full_grid_ieee.pdf',
#     format='pdf',
#     dpi=300,
#     bbox_inches='tight'
# )
#
# plt.show()


import matplotlib.pyplot as plt
import numpy as np

# ================= 专为 IEEE 缩放优化的学术风格配置 =================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 24,  # 全局基础字号大幅提升
    "axes.titlesize": 28,  # 子图标题加大 (1.0s, 2.0s等)
    "axes.labelsize": 24,  # X轴/Y轴名称加大
    "xtick.labelsize": 20,  # X轴刻度数字
    "ytick.labelsize": 20,  # Y轴刻度数字
    "legend.fontsize": 26,  # 全局图例字号加大
    "axes.linewidth": 2.5,  # 坐标轴边框加粗
    "xtick.major.width": 2.0,  # 刻度线加粗
    "ytick.major.width": 2.0
})

# ================= 时间标签配置 =================
# compact: 显示为 2.5k s
# exact:   显示为 2525 s
TIME_LABEL_MODE = 'exact'

# 时间标签字号
TIME_LABEL_FONTSIZE = 18

# 是否显示训练时间标签
SHOW_TIME_LABELS = True

# ================= 真实数据 =================
splits = np.array([
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9
])

# ================= 纯训练耗时，单位：秒 =================
# 顺序对应 10%、20%、...、90% 的训练数据比例
e2e_training_time = np.array([
    2525,
    5064,
    7573,
    9855,
    12717,
    14989,
    17398,
    20287,
    21891
], dtype=float)

oel_training_time = np.array([
    2589,
    4925,
    7633,
    9884,
    12346,
    14897,
    17651,
    19955,
    22169
], dtype=float)

e2e_l2 = {
    '1.0s': np.array([
        0.5401, 0.3800, 0.3541, 0.3664, 0.3150,
        0.2877, 0.3012, 0.3235, 0.2816
    ]),
    '2.0s': np.array([
        1.0772, 0.7490, 0.7107, 0.7451, 0.6480,
        0.6033, 0.6092, 0.6573, 0.5841
    ]),
    '3.0s': np.array([
        1.6739, 1.1795, 1.1240, 1.1852, 1.0747,
        1.0227, 1.0292, 1.1059, 0.9786
    ]),
    'avg': np.array([
        1.0971, 0.7695, 0.7296, 0.7656, 0.6792,
        0.6379, 0.6465, 0.6956, 0.6148
    ])
}

oel_l2 = {
    '1.0s': np.array([
        0.3117, 0.3168, 0.2831, 0.2858, 0.2764,
        0.2765, 0.2676, 0.2848, 0.2675
    ]),
    '2.0s': np.array([
        0.6033, 0.6046, 0.5519, 0.5543, 0.5367,
        0.5372, 0.5186, 0.5475, 0.5160
    ]),
    '3.0s': np.array([
        0.9842, 0.9899, 0.9158, 0.9160, 0.8776,
        0.8737, 0.8543, 0.8942, 0.8415
    ]),
    'avg': np.array([
        0.6331, 0.6371, 0.5836, 0.5854, 0.5636,
        0.5625, 0.5468, 0.5755, 0.5417
    ])
}

e2e_cr = {
    '1.0s': np.array([
        0.375, 0.098, 0.125, 0.121, 0.053,
        0.038, 0.063, 0.032, 0.089
    ]),
    '2.0s': np.array([
        0.895, 0.219, 0.150, 0.301, 0.180,
        0.158, 0.138, 0.316, 0.236
    ]),
    '3.0s': np.array([
        1.834, 0.511, 0.474, 0.547, 0.334,
        0.506, 0.258, 0.885, 0.514
    ]),
    'avg': np.array([
        1.035, 0.276, 0.250, 0.323, 0.189,
        0.234, 0.153, 0.411, 0.280
    ])
}

oel_cr = {
    '1.0s': np.array([
        0.045, 0.021, 0.032, 0.021, 0.021,
        0.000, 0.021, 0.000, 0.021
    ]),
    '2.0s': np.array([
        0.201, 0.213, 0.117, 0.191, 0.138,
        0.138, 0.170, 0.119, 0.138
    ]),
    '3.0s': np.array([
        0.382, 0.441, 0.370, 0.483, 0.404,
        0.301, 0.415, 0.395, 0.378
    ]),
    'avg': np.array([
        0.209, 0.225, 0.173, 0.232, 0.188,
        0.146, 0.202, 0.171, 0.179
    ])
}


def calc_edr(targets, errors):
    """
    对每个目标性能阈值，寻找首次达到该阈值所需的数据比例。
    """
    edrs = []

    for target in targets:
        valid_splits = splits[errors <= target]

        if len(valid_splits) > 0:
            edrs.append(valid_splits[0])
        else:
            edrs.append(np.nan)

    return np.array(edrs, dtype=float)


def format_training_time(seconds):
    """
    将训练时间格式化为图中的标签。
    """
    if TIME_LABEL_MODE == 'exact':
        return f'{int(round(seconds))} s'

    return f'{seconds / 1000:.1f}k s'


def get_step_segments(values):
    """
    找出阶梯曲线中每个连续水平段的起点和终点。

    返回：
        [(start_index, end_index), ...]
    """
    segments = []

    if len(values) == 0:
        return segments

    start_index = 0

    for index in range(1, len(values)):
        previous_value = values[start_index]
        current_value = values[index]

        both_nan = (
            np.isnan(previous_value)
            and np.isnan(current_value)
        )

        both_finite_and_equal = (
            np.isfinite(previous_value)
            and np.isfinite(current_value)
            and np.isclose(previous_value, current_value)
        )

        if not (both_nan or both_finite_and_equal):
            segments.append((start_index, index - 1))
            start_index = index

    segments.append((start_index, len(values) - 1))

    return segments


def edr_value_to_training_time(edr_value, training_times):
    """
    将 EDR 数据比例映射到对应的实测训练时间。
    """
    matched_indices = np.where(
        np.isclose(splits, edr_value)
    )[0]

    if len(matched_indices) == 0:
        return np.nan

    return training_times[matched_indices[0]]


def annotate_step_times(
        ax,
        targets,
        edr_values,
        training_times,
        color,
        vertical_offset,
        vertical_alignment
):
    """
    在每个 EDR 水平阶梯的中间位置标注对应训练时间。

    同一阶梯中的多个采样点只标注一次。
    """
    if not SHOW_TIME_LABELS:
        return

    segments = get_step_segments(edr_values)

    for start_index, end_index in segments:
        edr_value = edr_values[start_index]

        if not np.isfinite(edr_value):
            continue

        # 取水平阶梯的中间位置
        middle_index = (start_index + end_index) // 2

        target_x = targets[middle_index]
        target_y = edr_value

        training_time = edr_value_to_training_time(
            edr_value,
            training_times
        )

        if not np.isfinite(training_time):
            continue

        ax.annotate(
            format_training_time(training_time),
            xy=(target_x, target_y),
            xytext=(0, vertical_offset),
            textcoords='offset points',
            ha='center',
            va=vertical_alignment,
            fontsize=TIME_LABEL_FONTSIZE,
            color=color,
            bbox={
                'boxstyle': 'round,pad=0.12',
                'facecolor': 'white',
                'edgecolor': 'none',
                'alpha': 0.78
            },
            annotation_clip=True,
            zorder=10
        )


# 稍微增高画布，给巨型图例和标题留足空间
fig, axes = plt.subplots(2, 4, figsize=(24, 12))

horizons = ['1.0s', '2.0s', '3.0s', 'avg']

lines_for_legend = []
labels_for_legend = []

for col, horizon in enumerate(horizons):

    # ================= 第一行：L2 Error =================
    ax1 = axes[0, col]

    max_val = max(
        np.max(e2e_l2[horizon]),
        np.max(oel_l2[horizon])
    ) * 0.8

    min_val = min(
        np.min(e2e_l2[horizon]),
        np.min(oel_l2[horizon])
    ) * 1.05

    targets_l2 = np.linspace(
        max_val,
        min_val,
        200
    )

    edr_base_l2 = calc_edr(
        targets_l2,
        e2e_l2[horizon]
    )

    edr_oel_l2 = calc_edr(
        targets_l2,
        oel_l2[horizon]
    )

    rem_l2 = np.divide(
        edr_base_l2,
        edr_oel_l2,
        out=np.full_like(edr_base_l2, np.nan),
        where=np.isfinite(edr_base_l2)
              & np.isfinite(edr_oel_l2)
              & (edr_oel_l2 != 0)
    )

    # 线条加粗从 2.5 -> 4.0
    l1, = ax1.plot(
        targets_l2,
        edr_base_l2,
        '--',
        color='#2c7bb6',
        linewidth=4.0,
        drawstyle='steps-post'
    )

    l2, = ax1.plot(
        targets_l2,
        edr_oel_l2,
        '-',
        color='#d7191c',
        linewidth=4.0,
        drawstyle='steps-post'
    )

    ax1.set_title(
        f'L2 Error @ {horizon}',
        fontweight='bold',
        pad=15
    )

    ax1.set_xlabel(
        r'Target $\epsilon_{tgt}$ (m) $\rightarrow$ Stricter'
    )

    ax1.invert_xaxis()
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_ylim(-0.05, 1.05)

    ax1_rem = ax1.twinx()

    # 乘数线条加粗从 3.0 -> 5.0
    l3, = ax1_rem.plot(
        targets_l2,
        rem_l2,
        ':',
        color='#1a9641',
        linewidth=5.0,
        drawstyle='steps-post'
    )

    ax1_rem.set_ylim(0, 10)

    # 蓝色 E2E 时间标在线条上方
    annotate_step_times(
        ax=ax1,
        targets=targets_l2,
        edr_values=edr_base_l2,
        training_times=e2e_training_time,
        color='#2c7bb6',
        vertical_offset=9,
        vertical_alignment='bottom'
    )

    # 红色 OEL 时间标在线条下方
    annotate_step_times(
        ax=ax1,
        targets=targets_l2,
        edr_values=edr_oel_l2,
        training_times=oel_training_time,
        color='#d7191c',
        vertical_offset=-9,
        vertical_alignment='top'
    )

    if col == 0:
        ax1.set_ylabel(
            'Equivalent Data Ratio (EDR) $\\downarrow$',
            fontweight='bold'
        )

        lines_for_legend.extend([l1, l2, l3])

        labels_for_legend.extend([
            'EDR (Baseline E2E)   ',
            'EDR (Ours)   ',
            'REM (Efficiency Multiplier)'
        ])

    if col == 3:
        ax1_rem.set_ylabel(
            'REM Multiplier $\\uparrow$',
            color='#1a9641',
            fontweight='bold'
        )
    else:
        ax1_rem.set_yticklabels([])

    # ================= 第二行：Collision Rate =================
    ax2 = axes[1, col]

    max_val_cr = max(
        np.max(e2e_cr[horizon]),
        np.max(oel_cr[horizon])
    ) * 0.8

    min_val_cr = min(
        np.min(e2e_cr[horizon]),
        np.min(oel_cr[horizon])
    ) * 1.05

    targets_cr = np.linspace(
        max_val_cr,
        min_val_cr,
        200
    )

    edr_base_cr = calc_edr(
        targets_cr,
        e2e_cr[horizon]
    )

    edr_oel_cr = calc_edr(
        targets_cr,
        oel_cr[horizon]
    )

    rem_cr = np.divide(
        edr_base_cr,
        edr_oel_cr,
        out=np.full_like(edr_base_cr, np.nan),
        where=np.isfinite(edr_base_cr)
              & np.isfinite(edr_oel_cr)
              & (edr_oel_cr != 0)
    )

    ax2.plot(
        targets_cr,
        edr_base_cr,
        '--',
        color='#2c7bb6',
        linewidth=4.0,
        drawstyle='steps-post'
    )

    ax2.plot(
        targets_cr,
        edr_oel_cr,
        '-',
        color='#d7191c',
        linewidth=4.0,
        drawstyle='steps-post'
    )

    ax2.set_title(
        f'Collision Rate @ {horizon}',
        fontweight='bold',
        pad=15
    )

    ax2.set_xlabel(
        r'Target $\epsilon_{tgt}$ (%) $\rightarrow$ Stricter'
    )

    ax2.invert_xaxis()
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2.set_ylim(-0.05, 1.05)

    ax2_rem = ax2.twinx()

    ax2_rem.plot(
        targets_cr,
        rem_cr,
        ':',
        color='#1a9641',
        linewidth=5.0,
        drawstyle='steps-post'
    )

    ax2_rem.set_ylim(0, 10)

    # 蓝色 E2E 时间标在线条上方
    annotate_step_times(
        ax=ax2,
        targets=targets_cr,
        edr_values=edr_base_cr,
        training_times=e2e_training_time,
        color='#2c7bb6',
        vertical_offset=9,
        vertical_alignment='bottom'
    )

    # 红色 OEL 时间标在线条下方
    annotate_step_times(
        ax=ax2,
        targets=targets_cr,
        edr_values=edr_oel_cr,
        training_times=oel_training_time,
        color='#d7191c',
        vertical_offset=-9,
        vertical_alignment='top'
    )

    if col == 0:
        ax2.set_ylabel(
            'Equivalent Data Ratio (EDR) $\\downarrow$',
            fontweight='bold'
        )

    if col == 3:
        ax2_rem.set_ylabel(
            'REM Multiplier $\\uparrow$',
            color='#1a9641',
            fontweight='bold'
        )
    else:
        ax2_rem.set_yticklabels([])


# ================= 添加超大全局图例 =================
fig.legend(
    lines_for_legend,
    labels_for_legend,
    loc='upper center',
    bbox_to_anchor=(0.5, 0.98),
    ncol=3,
    frameon=True,
    fontsize=28,
    edgecolor='gray'
)

# 调整布局，顶部留出多达 12% 的空间放图例
plt.tight_layout(
    rect=[0, 0, 1, 0.88],
    h_pad=2.0,
    w_pad=1.5
)

plt.savefig(
    'edr_rem_with_training_time_ieee.pdf',
    format='pdf',
    dpi=300,
    bbox_inches='tight'
)

plt.savefig(
    'edr_rem_with_training_time_ieee.png',
    format='png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()