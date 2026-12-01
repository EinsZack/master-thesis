import matplotlib.pyplot as plt
import numpy as np

# 数据准备
bandwidths = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]  # 传输带宽 (MB/s)

# Scene1 数据
# CIFAR100
# scene1_data = {
#     'RS+UO': [905.55, 548.76, 431.32, 377.33, 347.84, 328.45],
#     'RS+GO': [1013.71, 591.47, 448.48, 378.06, 335.56, 307.33],
#     'DQN': [724.82, 565.89, 436.04, 369.81, 268.02, 243.72],
#     'SAC': [736.90, 429.00, 368.44, 338.16, 286.52, 274.41],
#     'GWPPO': [535.83, 354.15, 293.59, 263.31, 242.10, 233.03]
# }

scene1_data = {
    'RS+UO': [905.55, 668.83, 548.76, 477.64, 431.32, 399.65, 377.33, 360.71, 347.84, 336.99, 328.45],
    'RS+GO': [1013.71, 730.88, 591.47, 505.07, 448.48, 407.20, 378.06, 355.37, 335.56, 320.69, 307.57],
    'DQN': [583.86, 462.74, 402.18, 365.85, 341.62, 324.32, 311.34, 301.25, 293.17, 286.57, 281.06],
    'SAC': [610.68, 462.74, 374.87, 351.11, 341.62, 324.32, 317.82, 301.25, 297.13, 286.57, 281.06],
    'GWPPO': [535.83, 414.71, 354.15, 317.82, 293.59, 276.29, 263.31, 253.22, 242.10, 238.54, 233.03]
}

# scene2_data = {
#     # 'RS+RO': [449.28, 447.31, 435.87, 433.98, 436.94, 438.55],
#     'RS+UO': [419.91, 324.70, 293.93, 278.66, 269.24, 263.10],
#     'RS+GO': [437.49, 296.92, 249.83, 226.56, 212.62, 203.13],
#     'DQN': [278.85, 262.27, 258.35, 262.27, 258.35, 243.88 ],
#     'SAC': [299.41, 287.60, 269.41, 260.32, 232.88, 230.94 ],
#     'GWPPO': [176.21, 134.40, 126.52, 119.51, 112.49, 108.70 ]
# }

scene2_data = {
    'RS+UO': [419.91, 355.63, 324.70, 268.66, 293.93, 285.21, 278.66, 273.42, 269.28, 265.96, 263.10],
    'RS+GO': [437.49, 343.81, 296.92, 268.66, 249.83, 236.81, 226.56, 218.79, 212.44, 207.38, 203.13],
    'DQN': [315.32, 278.94, 260.75, 249.84, 242.56, 237.36, 233.47, 230.43, 228.01, 226.02, 224.37],
    'SAC': [297.21, 283.31, 260.75, 271.58, 222.76, 219.25, 237.83, 234.80, 232.38, 232.57, 243.88],
    'GWPPO': [255.93, 217.43, 199.41, 188.33, 181.06, 175.86, 171.96, 168.93, 166.50, 164.52, 162.90]
}

# # 算法名称、颜色和线型
# algorithms = ['RS+UO', 'RS+GO', 'DQN', 'SAC', 'GWPPO']
# colors = ['#ff0000', '#00ff00', '#ff7f0e', '#800080', '#1f77b4']
# linestyles = ['-', '-', '--', '--', '-']
# linewidths = [2, 2, 2, 2, 3]  # Ours 线条加粗
#
# # 绘制三张折线图
# # scenes_data = [scene1_data, scene2_data, scene3_data]
# # scene_names = ['scene1', 'scene2', 'scene3']
# scenes_data = [scene1_data, scene2_data]
# scene_names = ['Scenario 1', 'Scenario 2']
#
# for idx, (scene_data, scene_name) in enumerate(zip(scenes_data, scene_names)):
#     # 设置画布
#     plt.figure(figsize=(8, 5.5), dpi=300)  # 尺寸 600×549 像素
#
#     # 绘制每种算法的折线
#     for i, algo in enumerate(algorithms):
#         plt.plot(bandwidths, scene_data[algo], label=algo, color=colors[i],
#                  linestyle=linestyles[i], linewidth=linewidths[i], marker='p', markersize=5)
#
#     # 设置标题和轴标签
#     plt.title(f'{scene_name.capitalize()}', fontsize=18, pad=15)
#     plt.xlabel('Bandwidth (MB/s)', fontsize=18)
#     plt.ylabel('Average Epoch Latency (s)', fontsize=18)
#     plt.xticks(bandwidths, fontsize=12)
#     plt.tick_params(axis='both', which='major', labelsize=12)
#
#     # 图例设置：放置在图外右侧
#     plt.legend(loc='upper right', fontsize=12, frameon=True, edgecolor='black',
#                labelspacing=0.8, handletextpad=0.5, borderpad=0.8, bbox_to_anchor=(1.0, 1.0))
#
#     # 网格线
#     plt.grid(True, linestyle='--', alpha=0.7)
#
#     # 调整布局
#     plt.tight_layout()
#     plt.subplots_adjust(right=0.75)  # 为图例留空间
#
#     # 保存图片
#     plt.savefig(f'{scene_name}_latency.png', dpi=300, bbox_inches='tight')
#     plt.close()

algorithms = ['RS+UO', 'RS+GO', 'DQN', 'SAC', 'GWPPO']

# 1. 颜色配置：
# RS系列用灰色 (弱化)
# DQN/SAC用冷色/中性色 (次要对比)
# GWPPO用鲜艳的红色 (视觉中心)
colors = [
    '#B0B0B0',  # RS+UO: 浅灰
    '#696969',  # RS+GO: 深灰
    '#4682B4',  # DQN: SteelBlue (柔和蓝)
    '#E69F00',  # SAC: Orange (柔和橙，色盲友好)
    '#D62728'  # GWPPO: Matplotlib Red (鲜艳红)
]

# 2. 线型配置：
# 只有GWPPO是实线，其他为虚线或点划线
linestyles = [':', '--', '-.', '-.', '-']

# 3. 线宽配置：
# GWPPO最粗
linewidths = [1.5, 1.5, 2.0, 2.0, 3.0]

# 4. 标记点配置：
# GWPPO用五角星(*)，其他用常规形状
markers = ['o', 's', '^', 'v', '*']
marker_sizes = [6, 6, 7, 7, 15]  # 五角星稍微大一点才显眼

# 5. 图层层级 (Z-order)：
# 数字越大越靠上。确保 GWPPO 压在所有线上面
zorders = [1, 2, 3, 3, 10]
# --------------------

scenes_data = [scene1_data, scene2_data]
scene_names = ['Scenario 1', 'Scenario 2']

for idx, (scene_data, scene_name) in enumerate(zip(scenes_data, scene_names)):
    # 设置画布
    plt.figure(figsize=(6, 5.5), dpi=300)

    # 绘制每种算法的折线
    for i, algo in enumerate(algorithms):
        plt.plot(bandwidths, scene_data[algo],
                 label=algo,
                 color=colors[i],
                 linestyle=linestyles[i],
                 linewidth=linewidths[i],
                 marker=markers[i],
                 markersize=marker_sizes[i],
                 markeredgecolor='white',  # 给标记点加白边，防止重叠时看不清
                 markeredgewidth=0.5,
                 zorder=zorders[i])  # 关键：设置图层顺序

    # 设置标题和轴标签 (Times New Roman 是SCI期刊常用字体，这里用默认sans-serif，根据需要可改)
    # plt.title(f'{scene_name}', fontsize=20, weight='bold', pad=15)
    plt.xlabel('Bandwidth (MB/s)', fontsize=18)
    plt.ylabel('Average Epoch Latency (s)', fontsize=18)

    # 刻度设置
    plt.xticks(bandwidths, fontsize=14)
    plt.yticks(fontsize=14)
    plt.tick_params(axis='both', which='major', length=6, width=1)

    # 网格线：放在图层最下方
    plt.grid(True, linestyle='--', alpha=0.4, zorder=0)

    # 图例设置
    # 改动：framealpha=1.0 设为不透明，防止遮挡线条时看不清文字
    plt.legend(loc='upper right', fontsize=16,
               frameon=True, edgecolor='gray', framealpha=1.0,
               fancybox=False)  # fancybox=False 矩形边框更符合学术风

    # 调整布局
    plt.tight_layout()

    # 保存图片
    plt.savefig(f'{scene_name.replace(" ", "_")}_latency.png', dpi=300, bbox_inches='tight')
    plt.show()  # 如果在notebook里运行，加上这行
    plt.close()
