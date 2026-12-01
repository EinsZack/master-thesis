import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'Arial'  # 设置全局字体为Arial

# 绘制收敛曲线用
def acc_over_time(data, scene, graph, t_v, data_type='cifar'):
    scene = scene
    graph = graph  # 'acc_round' or 'acc_time' or 'loss_round' or 'loss_time'
    t_v = t_v  # 'train' or 'val'
    if t_v == 'train':
        graphtitle = 'Training'
    else:
        graphtitle = 'Validation'
    fedflas_acc = []
    # mergesfl_acc = []
    sfl_acc = []
    fedavg_acc = []
    # gas_acc = []

    fedflas_loss = []
    # mergesfl_loss = []
    sfl_loss = []
    fedavg_loss = []
    # gas_loss = []

    for line in data.strip().split('\n'):
        parts = line.split(',')
        train_or_val = parts[1]
        model_type = parts[2]
        loss = float(parts[3])
        acc = float(parts[4])

        if train_or_val == t_v:
            if model_type == 'fedflas':
                fedflas_acc.append(acc)
                fedflas_loss.append(loss)
            elif model_type == 'sfl':
                sfl_acc.append(acc)
                sfl_loss.append(loss)
            # elif model_type == 'mergesfl':
            #     mergesfl_acc.append(acc)
            #     mergesfl_loss.append(loss)
            elif model_type == 'fedavg':
                fedavg_acc.append(acc)
                fedavg_loss.append(loss)
            # elif model_type == 'gas':
            #     gas_acc.append(acc)
            #     gas_loss.append(loss)  # 如果有gas的loss数据，可以添加
    # 生成时间轴
    fedavg_epochtime = 424.4417
    sfl_epochtime = 242.1603
    # mergesfl_epochtime = 141.2455
    # gas_epochtime = 152.2337
    fedflas_epochtime = 98.7711


    fedflas_time = [(num + 1) * fedflas_epochtime for num in range(len(fedflas_acc))]  # 每轮3秒
    fedavg_time = [(num + 1) * fedavg_epochtime for num in range(len(fedavg_acc))]  # 每轮5秒
    sfl_time = [(num + 1) * sfl_epochtime for num in range(len(sfl_acc))]  # 每轮5秒
    # mergesfl_time = [(num + 1) * mergesfl_epochtime for num in range(len(mergesfl_acc))]  # 每轮5秒
    # gas_time = [(num + 1) * gas_epochtime for num in range(len(gas_acc))]  # 每轮5秒

    epochround = [i for i in range(1, len(fedflas_acc) + 1)]
    # 创建画布
    # plt.figure(figsize=(9, 5.5))
    # plt.figure(figsize=(6, 5.5), dpi=100)  # 设置图像大小和分辨率
    fig, ax1 = plt.subplots(figsize=(6, 5.5), dpi=100)  # 创建双坐标轴图

    # colors = ['#6baed6', '#74c476', '#fd8d3c', '#fdae6b', '#e377c2', '#9e9ac8']  #333333

    if graph == 'acc_round':
        plt.plot(epochround, fedavg_acc,
                 marker='p', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#6baed6', label='FedAVG')
        plt.plot(epochround, fedflas_acc,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#1f77b4', label='Fedflas')

        plt.title(f'{graphtitle} Accuracy Comparison', fontsize=14, pad=15)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.xticks(epochround)
        plt.ylim(0.2, 1.0)
        plt.xlim(1, 10)
    elif graph == 'acc_time':
        # 绘制双折线
        plt.plot(fedavg_time, fedavg_acc,
                 marker='p', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#6baed6', label='FedAVG')
        # plt.plot(mergesfl_time, mergesfl_acc,
        #          marker='v', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#CC6CE7', label='MergeSFL')
        plt.plot(sfl_time, sfl_acc,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#74c476', label='SFL')
        # plt.plot(gas_time, gas_acc,
        #          marker='*', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#FF00FF', label='GAS')
        plt.plot(fedflas_time, fedflas_acc,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#666666', label='FedFlas')


        plt.title(f'{graphtitle} Accuracy In Real Deployment', fontsize=18, pad=15)
        plt.xlabel(f'Running Time (seconds)', fontsize=18)
        plt.ylabel('Accuracy', fontsize=18)
        plt.xlim(0, 5000)
        plt.ylim(0.3, 0.92)

        # max_fedflas_acc = max(fedflas_acc)
        # max_fedavg_acc = max(fedavg_acc)
        # 获取每条曲线的最高 accuracy 值
        # plt.axhline(y=max_fedavg_acc, linestyle='--', linewidth=3, color='#ff7f0e', alpha=0.7)
        # plt.axhline(y=max_fedflas_acc, linestyle='--', linewidth=3, color='#1f77b4', alpha=0.7)

        plt.legend(loc='upper right',
                   fontsize=14,  # 增大图例文字大小
                   frameon=True,  # 显示图例边框
                   edgecolor='black',  # 图例边框颜色
                   labelspacing=0.8,  # 图例项之间的垂直间距
                   handletextpad=0.5,  # 图标与文字的水平间距
                   )

    elif graph == 'loss_time':
        # 绘制双折线
        plt.plot(fedavg_time, fedavg_loss,
                 marker='p', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#ff7f0e', label='FedAVG')
        plt.plot(fedflas_time, fedflas_loss,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#1f77b4', label='Fedflas')
        plt.title(f'{graphtitle} Loss Comparison', fontsize=24, pad=15)
        plt.xlabel(f'Cumulative {graphtitle} Time (seconds)', fontsize=22)
        plt.ylabel('Loss', fontsize=22)
        # plt.xlim(0, 17750)
        plt.xlim(0, 4000)
        plt.tick_params(axis='both', which='major', labelsize=12)  # 仅放大主要刻度标签
        # # 坐标轴优化
        # max_time = max(fedflas_time[-1], mergesfl_time[-1], sfl_time[-1]) + 10
        # plt.xlim(0, max_time)
        # 获取每条曲线的最低 loss 值
        # min_fedflas_loss = min(fedflas_loss)
        # min_mergesfl_loss = min(mergesfl_loss)
        # min_sfl_loss = min(sfl_loss)
        # min_gas_loss = min(gas_loss)  # 如果有gas的loss数据，可以添加
        # min_fedavg_loss = min(fedavg_loss)
    elif graph == "double":
        # 左侧纵轴：绘制loss曲线
        # ax1.plot(fedavg_time, fedavg_loss, marker='p', linestyle='--', linewidth=3, color='#ff7f0e', label='FedAVG Loss')
        ax1.plot(sfl_time, sfl_loss,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#2ca02c', label='SFL')
        ax1.plot(mergesfl_time, mergesfl_loss,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#CC6CE7', label='MergeSFL')
        ax1.plot(fedflas_time, fedflas_loss,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#1f77b4', label='Fedflas')
        ax1.set_xlabel(f'Cumulative {graphtitle} Time (seconds)', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12, color='black')
        ax1.tick_params(axis='y', labelcolor='black')

        # 右侧纵轴：绘制accuracy曲线
        ax2 = ax1.twinx()
        # ax2.plot(fedavg_time, fedavg_acc, marker='p', linestyle='-', linewidth=3, color='#ff7f0e', label='FedAVG Acc')
        ax2.plot(sfl_time, sfl_acc,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#2ca02c', label='SFL')
        ax2.plot(mergesfl_time, mergesfl_acc,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#CC6CE7', label='MergeSFL')
        ax2.plot(fedflas_time, fedflas_acc,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#1f77b4', label='Fedflas')
        ax2.set_ylabel('Accuracy', fontsize=12, color='black')
        ax2.tick_params(axis='y', labelcolor='black')

        # 设置loss和accuracy坐标轴范围（可根据实际情况调整）
        ax1.set_ylim(0.5, 1.5)
        ax2.set_ylim(0.4, 0.83)
        ax1.set_xlim(1, 3500)

    # 图表装饰

    plt.grid(True, linestyle='--', alpha=0.7)
    # plt.legend(loc='upper left',
    #            fontsize=20,  # 增大图例文字大小
    #            frameon=True,  # 显示图例边框
    #            edgecolor='black',  # 图例边框颜色
    #            labelspacing=0.8,  # 图例项之间的垂直间距
    #            handletextpad=0.5,  # 图标与文字的水平间距
    #            borderpad=0.8,  # 图例内部边距
    #            bbox_to_anchor=(1.05, 1.0)  # 微调图例位置（可选，防止图例覆盖图形）
    #            )
    # 显示图表
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    scene = 3
    # file_path = f"log/scene{scene}_model_compare_dist.csv"
    # file_path = f"log/fmnistlog/scene{scene}_model_compare.csv"
    file_path = f"log/cifar10_real_env/compare726.csv"
    # file_path = f"log/reallog/log.csv"
    df = pd.read_csv(file_path, header=None)  # 读取 CSV，无列名
    data = df.to_csv(index=False, header=False)  # 转换为字符串，不保留索引和列名

    # bar_graph('trans')
    # linegraph()
    # acc_over_time(data, scene, graph='acc_time', t_v='validation', data_type='cifar10')
    # acc_over_time(data, scene, graph='double', t_v='validation', data_type='cifar10')
    acc_over_time(data, scene, graph='acc_time', t_v='validation', data_type='fmnist')
    # acc_over_time(data, scene, graph='loss_time', t_v='train', data_type='cifar')
    # acc_over_time(data, scene, graph='loss_time', t_v='train', data_type='fmnist')
