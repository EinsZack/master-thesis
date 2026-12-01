import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'Arial'  # 设置全局字体为Arial


# 绘制柱状图用
def bar_graph(graph_type='train'):
    global data
    graph_type = graph_type
    # ------------ 参数配置 ------------
    # 定义场景数量和模型数量
    n_scenarios = 3  # 三个场景
    n_models = 4  # 四种模型
    barwidth = 0.3  # 柱子宽度
    # 数据示例 (三个场景，每个场景四种模型的精度)
    if graph_type == 'train':
        data = [
            [5.72775832, 13.77772, 15.413026, 36.022953],  # 场景1的单epoch运行时长
            [7.693382066, 16.8048, 19.017182, 36.022953],  # 场景2
            [7.311281716, 16.26802520, 17.235, 43.227544]  # 场景3
        ]
    elif graph_type == 'trans':
        data = [
            [31.522625, 28.3998125, 28.5081875, 4.58],
            [51.557625, 46.58775, 46.7503125, 6.87],
            [101.645125, 92.111875, 92.355625, 12.595]
        ]

    # 模型颜色（四种不同颜色）
    model_colors = ['#FFE0C1', '#FF7F00', '#91BFFA', '#EAEAEA']
    # 场景间的留白间隔
    space_between_scenarios = 1
    # ------------ 计算坐标 ------------
    # 每个场景的起始x坐标（动态计算）
    x_ticks = []
    scenario_positions = []  # 记录每个场景的中心位置（用于添加场景标签）
    x_start = 1  # 起始位置
    for i in range(n_scenarios):
        # 场景内四个模型占据的x轴位置（0~3, 5~8, 10~13...）
        x = [x_start + num * barwidth for num in range(n_models)]
        scenario_positions.append(np.mean(x))  # 场景中心位置（用于添加标签）
        x_ticks.extend(x)
        x_start = x[-1] + space_between_scenarios  # 更新下一个场景的起始位置
    # ------------ 绘图 ------------
    fig, ax = plt.subplots(figsize=(12, 6))
    # 绘制每个场景内的柱子
    for scenario_idx in range(n_scenarios):
        scenario_data = data[scenario_idx]
        start_x = x_ticks[scenario_idx * n_models]

        # 绘制四种模型的柱子
        for model_idx in range(n_models):
            x = start_x + model_idx * barwidth
            ax.bar(
                x,
                scenario_data[model_idx],
                color=model_colors[model_idx],
                width=barwidth,  # 宽度设为1确保无间隙
                edgecolor='black',
                linewidth=0.8,
                label=f'模型 {model_idx + 1}' if scenario_idx == 0 else None  # 只添加一次图例
            )
    # ------------ 样式调整 ------------
    # 设置x轴标签（场景名称）
    ax.set_xticks(scenario_positions)
    ax.set_xticklabels([f'scene {i + 1}' for i in range(n_scenarios)], fontsize=12)
    # 隐藏多余的刻度线
    ax.tick_params(axis='x', which='both', length=0, pad=15)  # 取消刻度线，增加标签间距
    # 设置y轴和标题
    if graph_type == 'train':
        ax.set_ylabel('Time (s)', fontsize=12)
        ax.set_title('不同场景下单个训练轮用时对比', fontsize=14, pad=20)
    elif graph_type == 'trans':
        ax.set_ylabel('Data (MB)', fontsize=12)
        ax.set_title('不同场景下单轮数据传输量对比', fontsize=14, pad=20)
    # 图例（模型颜色）
    handles = [plt.Rectangle((0, 0), 1, 1, color=model_colors[i]) for i in range(n_models)]
    ax.legend(handles, ['FedFlas', 'MergeSFL', 'SFL', 'FedAVG'], title='模型', title_fontsize=12,
              loc='upper left', bbox_to_anchor=(1, 1), fontsize=10)
    # 调整边界
    plt.tight_layout()
    plt.show()


# 绘制折线图用
def linegraph():
    global data
    # ------------ 模拟数据生成（根据实际数据替换此部分） ------------
    # 假设四种模型每个epoch的训练时间和精度提升不同
    models = {
        "Model 1": {
            "time_per_epoch": [1.0, 1.2, 1.1, 1.3],  # 每个epoch的训练时间（单位：分钟）
            "acc_per_epoch": [0.5, 0.65, 0.72, 0.78]  # 每个epoch结束时的精度
        },
        "Model 2": {
            "time_per_epoch": [2.0, 2.5, 2.2],
            "acc_per_epoch": [0.4, 0.68, 0.75]
        },
        "Model 3": {
            "time_per_epoch": [0.8, 0.9, 0.85, 0.88, 0.92],
            "acc_per_epoch": [0.3, 0.55, 0.7, 0.73, 0.76]
        },
        "Model 4": {
            "time_per_epoch": [3.0, 3.5],
            "acc_per_epoch": [0.6, 0.82]
        }
    }

    # ------------ 数据处理：计算全局时间轴 ------------
    def process_model_data(model_data):
        """将每个epoch的时间转换为累计时间，并生成时间-精度序列"""
        cumulative_time = np.cumsum(model_data["time_per_epoch"])  # 累计时间
        time_points = np.concatenate([[0], cumulative_time])  # 加入初始时刻0
        acc_points = np.concatenate(
            [[model_data["acc_per_epoch"][0]], model_data["acc_per_epoch"]])  # 初始精度=第一个epoch的初始值
        return time_points, acc_points

    # 生成所有模型的时间-精度数据
    model_plots = {}
    for name, data in models.items():
        time, acc = process_model_data(data)
        model_plots[name] = (time, acc)
    # ------------ 绘图 ------------
    plt.figure(figsize=(10, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # 为每个模型分配颜色
    markers = ['o', 's', 'D', '^']  # 不同标记区分模型
    # 绘制每条折线
    for idx, (name, (time, acc)) in enumerate(model_plots.items()):
        plt.plot(
            time,
            acc,
            label=name,
            color=colors[idx],
            marker=markers[idx],
            markersize=8,
            linewidth=2,
            linestyle='--' if idx == 3 else '-',  # 可选：用线型进一步区分
            alpha=0.8
        )
    # ------------ 图表装饰 ------------
    plt.xlabel("Training Time (minutes)", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title("Model Accuracy vs Training Time", fontsize=14, pad=20)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)  # 添加网格线
    # 设置坐标轴范围（可根据数据调整）
    plt.xlim(0, np.max([np.max(t) for t, _ in model_plots.values()]) + 1)
    plt.ylim(0.2, 0.9)
    plt.tight_layout()
    plt.show()


# 绘制收敛曲线用
def acc_over_time(data, scene, graph, t_v, data_type='cifar'):
    colors = ['#6baed6', '#74c476', '#fd8d3c', '#fdae6b', '#e377c2', '#555555']
    scene = scene
    graph = graph  # 'acc_round' or 'acc_time' or 'loss_round' or 'loss_time'
    t_v = t_v  # 'train' or 'val'
    if t_v == 'train':
        graphtitle = 'Training'
    else:
        graphtitle = 'Validation'
    fedflas_acc = []
    fedflasns_acc = []
    mergesfl_acc = []
    sfl_acc = []
    fedavg_acc = []
    gas_acc = []

    fedflas_loss = []
    fedflasns_loss = []
    mergesfl_loss = []
    sfl_loss = []
    fedavg_loss = []
    gas_loss = []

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
            # elif model_type == 'fsl':
            elif model_type == 'sfl':
                sfl_acc.append(acc)
                sfl_loss.append(loss)
            elif model_type == 'mergesfl':
                mergesfl_acc.append(acc)
                mergesfl_loss.append(loss)
            elif model_type == 'fedavg':
                fedavg_acc.append(acc)
                fedavg_loss.append(loss)
            elif model_type == 'gas':
                gas_acc.append(acc)
                gas_loss.append(loss)  # 如果有gas的loss数据，可以添加
            elif model_type == 'fedflasNoShare':
                fedflasns_acc.append(acc)
                fedflasns_loss.append(loss)
    # 生成时间轴
    if data_type == "cifar":
        if scene == 1:
            fedavg_epochtime = 725.305708709127
            sfl_epochtime = 403.294102571214
            mergesfl_epochtime = 452.494033902456
            gas_epochtime = 452.682186494257
            fedflas_epochtime = 91.96033169
        elif scene == 2:
            fedavg_epochtime = 477.434074
            sfl_epochtime = 211.220033067828
            mergesfl_epochtime = 243.160603545482
            gas_epochtime = 256.13599
            fedflas_epochtime = 78.16258258
        elif scene == 3:
            fedavg_epochtime = 257.224470137825
            sfl_epochtime = 138.471196441451
            mergesfl_epochtime = 154.696705710265
            gas_epochtime = 146.646001398686
            fedflas_epochtime = 57.2341
    elif data_type == "fmnist":
        if scene == 1:
            fedavg_epochtime = 52.3188875547985
            sfl_epochtime = 41.4647249814612
            mergesfl_epochtime = 46.3186371170478
            gas_epochtime = 46.1023663915445
            fedflas_epochtime = 15.2000
        elif scene == 2:
            fedavg_epochtime = 32.1543163097199
            sfl_epochtime = 25.5735151420512
            mergesfl_epochtime = 28.4666623948523
            gas_epochtime = 28.45474
            fedflas_epochtime = 9.99052603
        elif scene == 3:
            fedavg_epochtime = 20.316865147284
            sfl_epochtime = 15.1344967292985
            mergesfl_epochtime = 16.8344250586279
            gas_epochtime = 15.9230364251803
            fedflas_epochtime = 6.5212
    elif data_type == "cifar100":
        if scene == 1:
            fedavg_epochtime = 2583.19485616954
            sfl_epochtime = 1172.59436119072
            mergesfl_epochtime = 1354.64552742573
            gas_epochtime = 1357.72150926742
            fedflas_epochtime = 242.09937637
        elif scene == 2:
            fedavg_epochtime = 1580.88666
            sfl_epochtime = 727.920412
            mergesfl_epochtime = 837.6580519
            gas_epochtime = 998.2256
            fedflas_epochtime = 153.7373269
        elif scene == 3:
            fedavg_epochtime = 799.694626790379
            sfl_epochtime = 354.656474273249
            mergesfl_epochtime = 407.065143340902
            gas_epochtime = 382.049843841629
            fedflas_epochtime = 166.5047
    elif data_type == "mnist":
        if scene == 1:
            fedavg_epochtime = 60.68629349
            sfl_epochtime = 47.13598105
            mergesfl_epochtime = 52.30682053
            gas_epochtime = 52.3484397
            fedflas_epochtime = 13.49638574
        elif scene == 2:
            fedavg_epochtime = 32.1543163097199
            sfl_epochtime = 25.5735151420512
            mergesfl_epochtime = 28.4666623948523
            gas_epochtime = 28.45474
            fedflas_epochtime = 9.99052603
        elif scene == 3:
            fedavg_epochtime = 16.8610842989975
            sfl_epochtime = 14.2170375026834
            mergesfl_epochtime = 14.9736500886927
            gas_epochtime = 14.9860851050278
            fedflas_epochtime = 5.5421

    fedflas_time = [(num + 1) * fedflas_epochtime for num in range(len(fedflas_acc))]  # 每轮3秒
    fedflasns_time = [(num + 1) * fedflas_epochtime for num in range(len(fedflasns_acc))]  # 每轮3秒
    mergesfl_time = [(num + 1) * mergesfl_epochtime for num in range(len(mergesfl_acc))]  # 每轮3秒
    sfl_time = [(num + 1) * sfl_epochtime for num in range(len(sfl_acc))]  # 每轮3秒
    fedavg_time = [(num + 1) * fedavg_epochtime for num in range(len(fedavg_acc))]  # 每轮5秒
    gas_time = [(num + 1) * gas_epochtime for num in range(len(gas_acc))]  # 每轮5秒

    epochround = [i for i in range(1, len(fedflas_acc) + 1)]
    # 创建画布
    # plt.figure(figsize=(9, 5.5))
    plt.figure(figsize=(6, 5.5))
    if graph == 'acc_round':
        plt.plot(epochround, fedflas_acc,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#1f77b4', label='Fedflas')
        plt.plot(epochround, mergesfl_acc,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#CC6CE7', label='MergeSFL')
        plt.plot(epochround, sfl_acc,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#2ca02c', label='SFL')
        plt.plot(epochround, fedavg_acc,
                 marker='p', markersize=5,
                 linestyle='--', linewidth=2,
                 color='#ff7f0e', label='FedAVG')
        plt.title(f'{graphtitle} Accuracy Comparison', fontsize=14, pad=15)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.xticks(epochround)
        plt.ylim(0.2, 1.0)
    elif graph == 'acc_time':
        # 绘制双折线
        plt.plot(fedflas_time, fedflas_acc,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#1f77b4', label='Fedflas')
        plt.plot(mergesfl_time, mergesfl_acc,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#CC6CE7', label='MergeSFL')
        plt.plot(sfl_time, sfl_acc,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#2ca02c', label='SFL')
        plt.plot(fedavg_time, fedavg_acc,
                 marker='p', markersize=5,
                 linestyle='--', linewidth=3,
                 color='#ff7f0e', label='FedAVG')
        plt.plot(gas_time, gas_acc,
                 marker='*', markersize=5,
                 linestyle='-', linewidth=3,
                 color='#FF00FF', label='GAS')
        plt.title(f'{graphtitle} Accuracy Comparison', fontsize=14, pad=15)
        plt.xlabel(f'Cumulative {graphtitle} Time (seconds)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlim(0, 1000)
        plt.ylim(0.2, 0.6)
    elif graph == 'loss_time':
        # 绘制双折线
        # plt.plot(fedavg_time, fedavg_loss,
        #          marker='p', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#ff7f0e', label='FedAVG')
        # plt.plot(sfl_time, sfl_loss,
        #          marker='s', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#2ca02c', label='SFL')
        # plt.plot(mergesfl_time, mergesfl_loss,
        #          marker='v', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#CC6CE7', label='MergeSFL')
        # plt.plot(gas_time, gas_loss,
        #          marker='*', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#FF00FF', label='GAS')
        # plt.plot(fedflasns_time, fedflasns_loss,
        #          marker='^', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#d62728', label='FedFlasNS')  # New line for FedFlasNS
        # plt.plot(fedflas_time, fedflas_loss,
        #          marker='o', markersize=5,
        #          linestyle='-', linewidth=3,
        #          color='#1f77b4', label='FedFlas')
        plt.plot(fedavg_time, fedavg_loss,
                 marker='p', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[0], label='FedAVG')
        plt.plot(sfl_time, sfl_loss,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[1], label='SFL')
        plt.plot(mergesfl_time, mergesfl_loss,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[2], label='MergeSFL')
        plt.plot(gas_time, gas_loss,
                 marker='*', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[3], label='GAS')
        plt.plot(fedflasns_time, fedflasns_loss,
                 marker='^', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[4], label='FedFlasNS')  # New line for FedFlasNS
        plt.plot(fedflas_time, fedflas_loss,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=3,
                 color=colors[5], label='FedFlas')

        # plt.title(f'{graphtitle} Loss Comparison', fontsize=24, pad=15)
        plt.xlabel(f'Cumulative {graphtitle} Time (seconds)', fontsize=18)
        plt.ylabel('Training Loss', fontsize=18)
        # cifar100
        # plt.xlim(0, 30000)
        # plt.ylim(0.3, 4.5)
        # cifar10
        # plt.xlim(0,10000)
        # plt.ylim(0.0, 1.5)
        # fmnist
        # plt.xlim(0,700)
        # plt.ylim(0.0, 0.6)
        # mnist
        plt.xlim(0,700)
        plt.ylim(0.0, 0.3)
        # plt.xlim(0, 750)
        plt.tick_params(axis='both', which='major', labelsize=12)  # 仅放大主要刻度标签
        # # 坐标轴优化
        # max_time = max(fedflas_time[-1], mergesfl_time[-1], sfl_time[-1]) + 10
        # plt.xlim(0, max_time)
        # 获取每条曲线的最低 loss 值
        min_fedflas_loss = min(fedflas_loss)
        min_mergesfl_loss = min(mergesfl_loss)
        min_sfl_loss = min(sfl_loss)
        min_gas_loss = min(gas_loss)  # 如果有gas的loss数据，可以添加
        min_fedflasns_loss = min(fedflasns_loss)  # New minimum for FedFlasNS
        min_fedavg_loss = min(fedavg_loss)


        # 绘制水平虚线，匹配每条曲线的颜色
        # plt.axhline(y=min_fedavg_loss, linestyle='--', linewidth=3, color='#ff7f0e', alpha=0.7, label='FedAVG (min)')
        # plt.axhline(y=min_sfl_loss, linestyle='--', linewidth=3, color='#2ca02c', alpha=0.7, label='SFL (min)')
        # plt.axhline(y=min_mergesfl_loss, linestyle='--', linewidth=3, color='#CC6CE7', alpha=0.7,
        #             label='MergeSFL (min)')
        # plt.axhline(y=min_gas_loss, linestyle='--', linewidth=3, color='#FF00FF', alpha=0.7, label='GAS (min)')
        # plt.axhline(y=min_fedflasns_loss, linestyle='--', linewidth=3, color='#d62728', alpha=0.7,
        #             label='FedFlasNS (min)')  # New dashed line
        # plt.axhline(y=min_fedflas_loss, linestyle='--', linewidth=3, color='#1f77b4', alpha=0.7,
        #             label='FedFlas (min)')
        plt.axhline(y=min_fedavg_loss, linestyle='--', linewidth=3, color=colors[0], alpha=0.7, label='FedAVG (min)')
        plt.axhline(y=min_sfl_loss, linestyle='--', linewidth=3, color=colors[1], alpha=0.7, label='SFL (min)')
        plt.axhline(y=min_mergesfl_loss, linestyle='--', linewidth=3, color=colors[2], alpha=0.7,
                    label='MergeSFL (min)')
        plt.axhline(y=min_gas_loss, linestyle='--', linewidth=3, color=colors[3], alpha=0.7, label='GAS (min)')
        plt.axhline(y=min_fedflasns_loss, linestyle='--', linewidth=3, color=colors[4], alpha=0.7,
                    label='FedFlasNS (min)')  # New dashed line
        plt.axhline(y=min_fedflas_loss, linestyle='--', linewidth=3, color=colors[5], alpha=0.7,
                    label='FedFlas (min)')
    elif graph == 'loss_round':
        plt.plot(epochround, fedflas_loss,
                 marker='o', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#1f77b4', label='Fedflas')
        plt.plot(epochround, mergesfl_loss,
                 marker='v', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#CC6CE7', label='MergeSFL')
        plt.plot(epochround, sfl_loss,
                 marker='s', markersize=5,
                 linestyle='-', linewidth=2,
                 color='#2ca02c', label='SFL')
        plt.plot(epochround, fedavg_loss,
                 marker='p', markersize=5,
                 linestyle='--', linewidth=2,
                 color='#ff7f0e', label='FedAVG')
        plt.title(f'{graphtitle} Loss Comparison', fontsize=14, pad=15)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.xticks(epochround)
        # plt.ylim(0.2, 1.0)
    # 图表装饰

    plt.grid(True, linestyle='--', alpha=0.7)
    # plt.legend(loc='upper left',
    #            fontsize=10,  # 增大图例文字大小
    #            frameon=True,  # 显示图例边框
    #            edgecolor='black',  # 图例边框颜色
    #            labelspacing=0.8,  # 图例项之间的垂直间距
    #            handletextpad=0.5,  # 图标与文字的水平间距
    #            borderpad=0.8,  # 图例内部边距
    #            bbox_to_anchor=(1.05, 1.0)  # 微调图例位置（可选，防止图例覆盖图形）
    #            )
    plt.legend(loc='upper right',
               fontsize=14,  # 保持字体大小
               frameon=True,  # 显示图例边框
               edgecolor='black',  # 图例边框颜色
               labelspacing=0.3,  # 减小图例项之间的垂直间距，使行间距更紧凑
               handletextpad=0.5,  # 保持图标与文字的水平间距
               borderpad=0.5,  # 减小图例内部边距，使整体更紧凑
               bbox_to_anchor=(1.0, 1.0)  # 调整图例位置到右上角
               )
    # 显示图表
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    scene = 3
    file_path = f"graphdata/mnistlog/scene{scene}_compare.csv"
    # file_path = f"graphdata/fmnistlog/scene{scene}_compare.csv"
    # file_path = f"graphdata/cifar10log/scene{scene}_compare.csv"
    # file_path = f"graphdata/cifar100log/scene{scene}_compare.csv"
    # file_path = f"log/fmnistlog/scene{scene}_model_compare.csv"
    # file_path = f"log/cifar100Le/scene{scene}_compare.csv"
    df = pd.read_csv(file_path, header=None)  # 读取 CSV，无列名
    data = df.to_csv(index=False, header=False)  # 转换为字符串，不保留索引和列名

    # bar_graph('trans')
    # linegraph()
    acc_over_time(data, scene, graph='loss_time', t_v='train', data_type='mnist')
    # acc_over_time(data, scene, graph='acc_time', t_v='validation', data_type='cifar100')
    # acc_over_time(data, scene, graph='loss_time', t_v='train', data_type='cifar')
    # acc_over_time(data, scene, graph='loss_time', t_v='train', data_type='fmnist')
