import matplotlib.pyplot as plt
import numpy as np

# 数据准备
# LeNet5-MNIST 数据
mnist_data = {
    'scenario 1': [52.3189, 41.6111, 46.3186, 42.24568, 14.222],  # FedAVG, SFL, MergeSFL, GAS, FedFLAS
    'scenario 2': [32.1543, 25.5735, 28.4667, 28.45474, 9.9905],
    'scenario 3': [20.3169, 15.1345, 16.8344, 17.23564, 4.6955]
}

# LeNet2-CIFAR10 数据
cifar_data = {
    'scenario 1': [719.981, 318.524, 366.691, 398.12135, 70.769],
    'scenario 2': [477.454, 211.22, 243.161, 256.13599, 78.163],
    'scenario 3': [255.336, 110.646, 126.551, 144.33691, 24.379]
}

cifar100_data = {
    'scenario 1': [2592.26136, 1193.608626, 1373.551091, 1831.15667, 161.3569494],
    'scenario 2': [1580.88666, 727.920412, 837.6580519, 998.2256, 153.7373269],
    'scenario 3': [802.5014, 361.1162297, 412.9178485, 501.12123, 35.78609017]
}


# 框架名称和颜色
# frameworks = ['FedAVG', 'SFL', 'MergeSFL', 'FedFlaS']
# colors = ['#ff7f0e', '#2ca02c', '#CC6CE7', '#1f77b4']

frameworks = ['FedAVG', 'SFL', 'MergeSFL', 'GAS', 'FedFlas']
colors = ['#6baed6', '#74c476', '#fd8d3c', '#fdae6b', '#666666']
# colors = ['#6baed6', '#74c476', '#fd8d3c', '#fdae6b', '#e377c2', '#9e9ac8']  # FedAVG, SFL, MergeSFL, GAS, FedFlasNS, FedFLAS

# 柱状图设置
scenes = ['scenario 1', 'scenario 2', 'scenario 3']
n_scenes = len(scenes)
n_frameworks = len(frameworks)
bar_width = 0.15  # 柱子宽度
index = np.arange(n_scenes)  # scene 的位置

# 绘制 LeNet5-MNIST 图
plt.figure(figsize=(8, 6), dpi=300)  # 尺寸 600×549 像素
for i in range(n_frameworks):
    # 提取每个框架的数据
    latencies = [mnist_data[scene][i] for scene in scenes]
    plt.bar(index + i * bar_width, latencies, bar_width, label=frameworks[i], color=colors[i])

# 设置标题和轴标签
plt.title('LeNet5-FMNIST Latency Comparison', fontsize=18, pad=15)
# plt.xlabel('Scene', fontsize=22)
plt.ylabel('One Epoch Training Latency (s)', fontsize=18)
plt.xticks(index + bar_width * (n_frameworks - 1) / 2, scenes, fontsize=12)
plt.tick_params(axis='both', which='major', labelsize=12)

# 图例设置
plt.legend(loc='upper right', fontsize=12, frameon=True, edgecolor='black',
           labelspacing=0.8, handletextpad=0.5, borderpad=0.8, bbox_to_anchor=(1.00, 1.0))

# 网格线
plt.grid(True, linestyle='--', alpha=0.7, axis='y')

# 调整布局
plt.tight_layout()
plt.subplots_adjust(right=0.75)  # 为图例留空间

# 保存图片
plt.savefig('mnist_latency.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制 LeNet12-CIFAR10 图====================================================================
plt.figure(figsize=(8, 6), dpi=300)  # 尺寸 600×549 像素
for i in range(n_frameworks):
    latencies = [cifar_data[scene][i] for scene in scenes]
    plt.bar(index + i * bar_width, latencies, bar_width, label=frameworks[i], color=colors[i])

# 设置标题和轴标签
plt.title('LeNet128-CIFAR10 Latency Comparison', fontsize=18, pad=15)
# plt.xlabel('Scene', fontsize=22)
plt.ylabel('One Epoch Training Latency (s)', fontsize=18)
plt.xticks(index + bar_width * (n_frameworks - 1) / 2, scenes, fontsize=12)
plt.tick_params(axis='both', which='major', labelsize=12)

# 图例设置
plt.legend(loc='upper right', fontsize=12, frameon=True, edgecolor='black',
           labelspacing=0.8, handletextpad=0.5, borderpad=0.8, bbox_to_anchor=(1.00, 1.0))

# 网格线
plt.grid(True, linestyle='--', alpha=0.7, axis='y')

# 调整布局
plt.tight_layout()
plt.subplots_adjust(right=0.75)

# 保存图片
plt.savefig('cifar_latency.png', dpi=300, bbox_inches='tight')
plt.close()

# 绘制 LeNet12-CIFAR100 图====================================================================

plt.figure(figsize=(8, 6), dpi=300)  # 尺寸 600×549 像素
for i in range(n_frameworks):
    # 提取每个框架的数据
    latencies = [cifar100_data[scene][i] for scene in scenes]
    plt.bar(index + i * bar_width, latencies, bar_width, label=frameworks[i], color=colors[i])

# 设置标题和轴标签
plt.title('LeNet256-CIFAR100 Latency Comparison', fontsize=18, pad=15)
# plt.xlabel('Scene', fontsize=22)
plt.ylabel('One Epoch Training Latency (s)', fontsize=18)
plt.xticks(index + bar_width * (n_frameworks - 1) / 2, scenes, fontsize=12)
plt.tick_params(axis='both', which='major', labelsize=12)

# 图例设置
plt.legend(loc='upper right', fontsize=12, frameon=True, edgecolor='black',
           labelspacing=0.8, handletextpad=0.5, borderpad=0.8, bbox_to_anchor=(1.00, 1.0))

# 网格线
plt.grid(True, linestyle='--', alpha=0.7, axis='y')

# 调整布局
plt.tight_layout()
plt.subplots_adjust(right=0.75)  # 为图例留空间

# 保存图片
plt.savefig('cifar100_latency.png', dpi=300, bbox_inches='tight')
plt.close()