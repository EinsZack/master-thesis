import matplotlib.pyplot as plt
import numpy as np

# colors = ['#6baed6', '#74c476', '#fd8d3c', '#fdae6b', '#e377c2', '#9e9ac8'] #666666
# Data
methods = ['FedAVG', 'SFL', 'FedFlas']
times = [424.4417, 242.1603, 98.7711]
colors = ['#6baed6', '#74c476', '#666666']

# Create figure and axis
fig, ax = plt.subplots(figsize=(3, 5.5), dpi=100)

# 设置位置
x = 0
bar_width = 0.08
offsets = [-bar_width, 0, bar_width]

# 绘图
for i in range(len(times)):
    ax.bar(x + offsets[i], times[i], width=bar_width, color=colors[i], label=methods[i])

# 设置x轴标签
ax.set_xticks([x])
ax.set_xticklabels(['Method'], fontsize=18)
plt.title(f'Epoch Training Latency', fontsize=16, pad=15)
# 设置x轴范围以留白
ax.set_xlim(-0.3, 0.3)

# 设置y轴
ax.set_ylabel('Training Time (seconds)', fontsize=18, color='black')
ax.set_ylim(0, 450)
ax.set_yticks(range(0, 450, 50))
ax.tick_params(axis='y', labelcolor='black')

# 图例右上角
ax.legend(loc='upper right', fontsize=14, edgecolor='black')

# plt.legend(loc='upper right',
#            fontsize=14,  # 增大图例文字大小
#            frameon=True,  # 显示图例边框
#            edgecolor='black',  # 图例边框颜色
#            labelspacing=0.8,  # 图例项之间的垂直间距
#            handletextpad=0.5,  # 图标与文字的水平间距
#            )

# 布局优化
plt.tight_layout()
plt.show()
