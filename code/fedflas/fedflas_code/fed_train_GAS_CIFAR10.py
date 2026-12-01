import argparse
import copy
import os
import time
import gc

import torch
import torchvision
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.utils.data as data
from torch import optim
from itertools import cycle

from tqdm import tqdm
from models.LeNet import LeNet
# from models.SplitLeNet import SplitLeNet_split, SplitLeNet_combine, SplitLeNet
# from models.SplitLeNet import *
from utils.log_grad_weight import *
from utils.utils import *
from data1 import dataSplit
from utils.fedserver_utils import *
# from models.MobileNet124 import *
# from models.MobileNetGAS import *
# from models.SplitLeNet_12_100 import *
from models.SplitLeNet_12 import *
from utils.GAS_component import *

# import torch.distributed as dist
data_dir = 1

def get_args():
    parser = argparse.ArgumentParser(description='CNN_Fused_Fed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据集路径
    parser.add_argument("--dataset_dir", type=str, default=f'./data{data_dir}',
                        help='dataset directory, you can change it to \'./data_cifar\'')
    # 训练设置
    # dataloader载入线程
    parser.add_argument('--num_workers', type=int, default=0, metavar='N',
                        help='number of workers to fetch data (default: 8)')
    # batchsize
    parser.add_argument('--batch_size', type=int, default=64, metavar='N',
                        help='training batch size (default: 4)')
    # 训练总轮数
    parser.add_argument('--epochs', type=int, default=50, metavar='N',
                        help='number of epochs to train (default: 60)')
    # 开始轮数
    parser.add_argument('--start_epoch', type=int, default=1, metavar='N',
                        help='start epoch of training (default: 1)')
    # 是否关闭cuda
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='disables CUDA training')
    # 保存训练日志的文件夹
    parser.add_argument('--logdir', type=str, default='./log/cifar10log',
                        help='target log directory')
    # 保存模型ckpt的文件夹
    parser.add_argument('--ckptdir', type=str, default='./ckpt',
                        help='target log directory')
    # 设置随机数种子以复现
    parser.add_argument('--seed', type=int, default=443, metavar='S',
                        help='random seed (default: 443)')
    # 加载最近训练的模型并继续训练
    parser.add_argument('--resume', type=str, default='./ckpt/mnist_latest_checkpoint.pth',
                        help='load model from a .pth file')
    # # 加载最优模型进行测试
    # parser.add_argument('--resume', type=str, default='./ckpt/mnist_best_checkpoint.pth',
    #                     help='load model from a .pth file')

    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.0002)')

    return parser.parse_args()


def validate(global_model, optimizer, scene,
             test_loader, device, loss_function, epoch, best_acc, args):
    global_model.eval()

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    with torch.no_grad():
        for step, (x, y) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)

            """fused layer策略"""
            y_pred_fused = global_model(x, [1, 1])
            loss_fused = loss_function(y_pred_fused, y)

            pred_fused = y_pred_fused.argmax(dim=1)
            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(loss_fused.item(), x.size(0))
            acc_fused_meter.update(correct_fused / x.size(0), x.size(0))
    avg_acc_fused = acc_fused_meter.avg

    save_dict = {
        'epoch': epoch,
        'global_state_dict': global_model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    # 保存最新的检查点
    torch.save(save_dict, os.path.join(args.ckptdir, f'gas_cifar10_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'gas_cifar10_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'gas_cifar10_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'gas_cifar10_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,gas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train(client_list, es, optimizer_list, optimizer_es, scene,
          train_loader, device, loss_function, epoch, num_epochs, args):
    for client in client_list:
        client.train()
    es.train()

    train_loss_list = []
    train_acc_list = []

    loss_list = []
    acc_list = []

    # 两个指标
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    # 定义GAS要用到的变量
    user_parti_num = len(client_list)  # 每次参与训练的用户数
    clip_grad = False  # 是否使用梯度裁剪
    Generate = True  # 是否使用生成梯度更新es
    Sample_Frequency = 3  # 每隔多少轮更新一次es
    num_label = 10  # Assuming CIFAR-100
    batchSize = 64  # Assuming batch size of 64
    # num_steps = max(len(loader) for loader in train_loader)  # Number of batches per
    num_steps = max(len(loader) for loader in train_loader)  # Number of batches per

    # 初始化GAS组件
    stats = IncrementalStats(device=device)  # 用于维护GAS生成器
    order = np.arange(len(client_list))  # All clients participate, no subsampling
    np.random.shuffle(order)  # Randomize order for selection
    usersParam = [copy.deepcopy(client.state_dict()) for client in client_list]
    concat_features = None  # es端保留的特征集合
    concat_labels = None  # 特征集合对应的标签集合
    concat_weight_counts = None
    count_concat = 0
    local_epoch = epoch
    feature_shape = None
    total_weight_count = 1
    client_weights = [1 for _ in range(len(client_list))]  # Initialize weight_count for each client
    # client_iters = [iter(loader) for loader in train_loader]  # Create iterators for each client
    client_iters = [cycle(loader) for loader in train_loader]  # Use cycle to create infinite iterators
    with tqdm(total=num_steps, desc=f"Epoch {epoch}/{num_epochs}", ncols=100) as pbar:
        for step in range(num_steps):
            concat_features = None
            concat_labels = None
            concat_weight_counts = None
            count_concat = 0

            for client_id in order:
                client = client_list[client_id]
                # loader = train_loader[client_id]
                optimizer = optimizer_list[client_id]

                # Get data from train_loader
                # try:
                images, labels = next(client_iters[client_id])
                # except StopIteration:
                #     # Reset iterator if exhausted
                #     client_iters[client_id] = iter(train_loader[client_id])
                #     images, labels = next(client_iters[client_id])

                images, labels = images.to(device), labels.to(device)
                # client-side computation
                cutout = client(images, [1, 0])  # Local computation
                if feature_shape is None:
                    feature_shape = cutout[0].shape
                # Weight vector for activation
                weight_count = client_weights[client_id]
                weight_vector = torch.tensor([weight_count] * cutout.size(0), device=device)

                # Concatenate activations
                features = cutout.detach()
                count_concat += 1
                if concat_features is None:
                    concat_features = features
                    concat_labels = labels
                    concat_weight_counts = weight_vector
                else:
                    concat_features = torch.cat((concat_features, features), dim=0)
                    concat_labels = torch.cat((concat_labels, labels), dim=0)
                    concat_weight_counts = torch.cat((concat_weight_counts, weight_vector), dim=0)

                # Update client weight
                client_weights[client_id] += 1
                # Client-side model update
                local_output = es(cutout, [0, 1])  # ES computation
                local_loss = loss_function(local_output, labels)  # No logit adjustment

                pred = local_output.argmax(dim=1)
                correct = (pred == labels).sum().item()
                batch_size = labels.size(0)
                loss_meter.update(local_loss.item(), batch_size)
                acc_meter.update(correct / batch_size, batch_size)
                # BP
                optimizer.zero_grad()
                optimizer_es.zero_grad()
                local_loss.backward()
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(parameters=client.parameters(), max_norm=10)
                optimizer.step()
                usersParam[client_id] = copy.deepcopy(client.state_dict())
                # print(f"Before step {step}, Mem: {torch.cuda.memory_allocated() / 1024 / 1024:.2f} MB")

                # del images, labels
                # gc.collect()  # Force garbage collection

            # Server-side update after collecting activations from all clients
            if count_concat == user_parti_num:
                # Update activation distributions
                unique_labels, counts = concat_labels.unique(return_counts=True)
                label_weights = {}
                concat_weight_counts = concat_weight_counts.to(device)
                for label in unique_labels:
                    mask = (concat_labels == label)
                    weights_of_label = concat_weight_counts[mask].float()
                    label_weights[label.item()] = weights_of_label.sum().item()

                # Calculate mean and variance
                # flatten_features = concat_features.flatten(start_dim=1)
                # for label in unique_labels:
                #     mask = (concat_labels == label)
                #     features_of_label = flatten_features[mask]
                #     weights_of_label = concat_weight_counts[mask].float()
                #     total_weight = weights_of_label.sum()
                #     mean_feature = torch.sum(features_of_label * weights_of_label[:, None], dim=0) / total_weight
                #     centered_features = features_of_label - mean_feature
                #     cov_matrix = torch.matmul((centered_features * weights_of_label[:, None]).T,
                #                               centered_features) / total_weight
                #     stats.update(mean_feature, cov_matrix, label_weights[label.item()], label.item())
                flatten_features = concat_features.flatten(start_dim=1)
                feature_dim = flatten_features.size(1)

                for label in unique_labels:
                    mask = (concat_labels == label)
                    features_of_label = flatten_features[mask]
                    weights_of_label = concat_weight_counts[mask].float()
                    total_weight = weights_of_label.sum()

                    if features_of_label.size(0) < 2 or total_weight.item() < 1e-6:
                        mean_feature = torch.zeros(feature_dim, device=device)
                        variance_feature = torch.ones(feature_dim, device=device) * 1e-3  # 近似方差，避免0
                        stats.update(mean_feature, variance_feature, label_weights[label.item()], label.item())
                        continue

                    # 加权均值
                    mean_feature = torch.sum(features_of_label * weights_of_label[:, None], dim=0) / total_weight

                    # 计算每维方差，近似协方差矩阵对角线
                    centered_features = features_of_label - mean_feature
                    squared_features = centered_features ** 2
                    variance_feature = torch.sum(squared_features * weights_of_label[:, None], dim=0) / total_weight

                    # 直接存储方差信息，生成时以对角矩阵近似
                    stats.update(mean_feature, variance_feature, label_weights[label.item()], label.item())

                # Generate activations if enabled
                if Generate and (step + 1) % Sample_Frequency == 0:
                    all_labels_have_stats = all(stats.get_stats(label) != (None, None) for label in range(num_label))
                    if all_labels_have_stats:  # 只有在所有类别都有统计信息时才生成
                        concat_features, concat_labels = sample_or_generate_features(
                            concat_features, concat_labels, batchSize, num_label, feature_shape, device, stats
                        )
                        # concat_features, concat_labels = sample_or_generate_features_warmup(
                        #     concat_features, concat_labels, batchSize, num_label, feature_shape, device, stats, epoch, 10
                        # )

                # Server-side model update
                for param in es.parameters():
                    param.requires_grad = True
                final_output = es(concat_features, [0, 1])  # ES computation with fused layer
                loss = loss_function(final_output, concat_labels.long())
                optimizer_es.zero_grad()
                loss.backward()
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(parameters=es.parameters(), max_norm=10)
                optimizer_es.step()

                # Update metrics
                # running_loss = loss.item()
                # pred = final_output.argmax(dim=1)
                # correct = (pred == concat_labels).sum().item()
                # loss_meter.update(running_loss, concat_features.size(0))
                # acc_meter.update(correct / concat_features.size(0), concat_features.size(0))

                # Log metrics for this step
                # print(
                #     f'Epoch {epoch}/{num_epochs} | Step {step + 1}/{num_steps} | Loss: {loss_meter.avg:.4f} | Acc: {acc_meter.avg:.4f}')
                train_loss_list.append(loss_meter.avg)
                train_acc_list.append(acc_meter.avg)

                pbar.set_postfix({
                    'Loss': f"{loss_meter.avg:.4f}",
                    'Acc': f"{acc_meter.avg:.4f}"
                })
                pbar.update(1)
            # ===================================================================================

    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_meter.avg:.4f} | Acc_avg: {acc_meter.avg:.4f}')
    logfile = os.path.join(args.logdir, f'gas_cifar10_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(
            f'{epoch},train,gas,{loss_meter.avg},{acc_meter.avg}\n')
    return client_list

def train_sync(client_list, es, optimizer_list, optimizer_es, scene, train_loader, device, loss_function, epoch, num_epochs, args):
    """
    完整epoch同步逻辑：
    1. 每个客户端完整遍历数据，上传特征
    2. ES后半段计算
    3. 收集齐所有客户端数据，ES端更新
    """
    for client in client_list:
        client.train()
    es.train()

    num_clients = len(client_list)
    client_weights = [1 for _ in range(num_clients)]  # 每个客户端的权重计数
    batchSize = 64  # Assuming batch size of 64
    stats = IncrementalStats(device=device)
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    feature_shape = None

    # 迭代器，确保每个客户端数据循环遍历
    client_iters = [cycle(loader) for loader in train_loader]
    num_steps = max(len(loader) for loader in train_loader)

    with tqdm(total=num_steps, desc=f"[Epoch {epoch}/{num_epochs}]", ncols=100) as pbar:
        for step in range(num_steps):
            concat_features_list = []
            concat_labels_list = []
            concat_weight_counts_list = []

            for client_id, (client, optimizer, loader_iter) in enumerate(zip(client_list, optimizer_list, client_iters)):
                images, labels = next(loader_iter)
                images, labels = images.to(device), labels.to(device)

                # 客户端前半段计算
                cutout = client(images, [1, 0])
                if feature_shape is None:
                    feature_shape = cutout[0].shape

                # 记录特征及标签
                features = cutout.detach()
                concat_features_list.append(features)
                concat_labels_list.append(labels)
                weight_count = client_weights[client_id]
                weight_vector = torch.tensor([weight_count] * features.size(0), device=device)
                concat_weight_counts_list.append(weight_vector)

                # ES后半段计算
                local_output = es(cutout, [0, 1])
                local_loss = loss_function(local_output, labels.long())

                optimizer.zero_grad()
                optimizer_es.zero_grad()
                local_loss.backward()
                optimizer.step()
                client_weights[client_id] += 1  # 更新客户端权重

            # 收集齐所有客户端，ES端模型更新
            concat_features = torch.cat(concat_features_list, dim=0)
            concat_labels = torch.cat(concat_labels_list, dim=0)
            concat_weight_counts = torch.cat(concat_weight_counts_list, dim=0)

            # 更新统计信息
            flatten_features = concat_features.flatten(start_dim=1)
            feature_dim = flatten_features.size(1)
            unique_labels = concat_labels.unique(return_counts=False)

            label_weights = {}
            for label in unique_labels:
                mask = (concat_labels == label)
                weights_of_label = concat_weight_counts[mask].float()
                label_weights[label.item()] = weights_of_label.sum().item()

            for label in unique_labels:
                mask = (concat_labels == label)
                features_of_label = flatten_features[mask]
                weights_of_label = concat_weight_counts[mask].float()
                total_weight = weights_of_label.sum()

                if features_of_label.size(0) < 2 or total_weight.item() < 1e-6:
                    mean_feature = torch.zeros(feature_dim, device=device)
                    variance_feature = torch.ones(feature_dim, device=device) * 1e-3
                else:
                    mean_feature = torch.sum(features_of_label * weights_of_label[:, None], dim=0) / total_weight
                    centered_features = features_of_label - mean_feature
                    squared_features = centered_features ** 2
                    variance_feature = torch.sum(squared_features * weights_of_label[:, None], dim=0) / total_weight

                stats.update(mean_feature, variance_feature, label_weights[label.item()], label.item())

            # 生成增强（可选）
            all_labels_have_stats = all(stats.get_stats(label) != (None, None) for label in range(100))
            if all_labels_have_stats:
                concat_features, concat_labels = sample_or_generate_features(
                    concat_features, concat_labels, batchSize, num_labels=100, original_shape=feature_shape, device=device, stats=stats
                )

            # ES端最终更新
            for param in es.parameters():
                param.requires_grad = True
            final_output = es(concat_features, [0, 1])
            loss = loss_function(final_output, concat_labels.long())

            optimizer_es.zero_grad()
            loss.backward()
            optimizer_es.step()

            # 记录指标
            pred = final_output.argmax(dim=1)
            correct = (pred == concat_labels).sum().item()
            loss_meter.update(loss.item(), concat_features.size(0))
            acc_meter.update(correct / concat_features.size(0), concat_features.size(0))

            pbar.set_postfix({
                'Loss': f"{loss_meter.avg:.4f}",
                'Acc': f"{acc_meter.avg:.4f}"
            })
            pbar.update(1)

    return client_list

def main():
    scene = 3  # 三种场景设置
    num_clients = 3
    if scene == 1:
        num_clients = 3
    elif scene == 2:
        num_clients = 5
    elif scene == 3:
        num_clients = 10

    # 启用CUDNN自动优化
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    my_args = get_args()

    # 设置随机种子方便复现
    if my_args.seed is not None:
        set_random_seed(my_args.seed)
    # 保存预训练模型的文件夹
    if not os.path.exists(my_args.ckptdir):
        os.makedirs(my_args.ckptdir)
    # 保存训练日志的文件夹
    if not os.path.exists(my_args.logdir):
        os.makedirs(my_args.logdir)
    # 选择是否使用CUDA训练
    use_cuda = not my_args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    # 最佳正确率
    best_acc = [-1.0]
    # 创建模型 4个client
    # 根据编号，分配不同的模型，由于我们只有两台机器，所以每个持有两个client，但为了少修改代码，我们还是用4个client
    # 后续在代码中消除另两个client的存在
    client_list = []
    optimizer_list = []
    scheduler_list = []
    global_model = SplitLeNet12().to(device)
    if scene == 1:
        for i in range(3):
            client_list.append(SplitLeNet12().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=50))
    elif scene == 2:
        for i in range(5):
            client_list.append(SplitLeNet12().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=50))
    elif scene == 3:
        for i in range(10):
            client_list.append(SplitLeNet12().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=50))
    es = SplitLeNet12().to(device)
    for c in client_list:
        c.load_state_dict(global_model.state_dict())
    es.load_state_dict(global_model.state_dict())
    # optimizer_es = optim.Adam(es.parameters(), lr=my_args.lr)
    optimizer_es = optim.SGD(es.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4)
    scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_es, T_max=50))

    # 设置数据集和DataLoader
    # train_data = torchvision.datasets.MNIST(root=my_args.dataset_dir,
    #                                         train=True,
    #                                         transform=torchvision.transforms.ToTensor(),
    #                                         download=True)
    # train_loader = data.DataLoader(train_data,
    #                                batch_size=my_args.batch_size,
    #                                shuffle=True,
    #                                num_workers=my_args.num_workers,
    #                                drop_last=True)
    # train_data = torchvision.datasets.CIFAR10(root=my_args.dataset_dir,
    #                                           train=True,
    #                                           transform=torchvision.transforms.Compose([
    #                                               torchvision.transforms.Resize((60, 60)),
    #                                               torchvision.transforms.ToTensor()
    #                                           ]),
    #                                           download=True)
    # train_loader = data.DataLoader(train_data,
    #                                batch_size=my_args.batch_size,
    #                                shuffle=False,
    #                                num_workers=my_args.num_workers,
    #                                drop_last=True)

    client_datasets = dataSplit.get_non_iid_split(
        dataset='cifar',
        save_dir=f'data{data_dir}/cifar10_scene{scene}',
        num_clients=num_clients,
    )
    client_loaders = [
        data.DataLoader(
            ds,
            batch_size=64,
            shuffle=True,
            num_workers=0,  # 根据CPU核心数调整
            pin_memory=True,  # 启用内存锁页（GPU训练时建议开启）
            drop_last=True
        ) for ds in client_datasets
    ]
    data_size = [len(ds) for ds in client_datasets]

    # 验证集，也是测试集
    test_dataset = torchvision.datasets.CIFAR10(
        root=f'./data{data_dir}',
        train=False,  # 使用官方测试集
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.Resize(60),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
    )

    test_loader = data.DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,  # 根据CPU核心数调整
        pin_memory=True,  # 启用内存锁页（GPU训练时建议开启）
        drop_last=False
    )

    # 定义损失函数和优化器
    loss_function = nn.CrossEntropyLoss()

    total_duration = 0
    avg_batch_times = []
    # 训练模型
    for epoch in range(my_args.start_epoch, my_args.epochs + 1):
        # decision = get_decision()
        epoch_start_time = time.time()
        client_list = train(client_list, es, optimizer_list, optimizer_es, scene,
                            client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        # (client_list, es, optimizer_list, optimizer_es, train_loader, device, loss_function, epoch, num_epochs)
        # 每n轮进行一次模型聚合，然后更新所有client的模型，并validate
        if epoch % 1 == 0:
            global_model = aggregate_weights_gas(global_model, client_list, es, data_size, device)
            updata_model(global_model, client_list)
            validate(global_model, optimizer_list[0], scene, test_loader, device, loss_function, epoch, best_acc,
                     my_args)
        epoch_duration = time.time() - epoch_start_time
        # batch_time = epoch_duration / len(train_loader)
        # avg_batch_times.append(batch_time)
        total_duration += epoch_duration
        print(f"epoch time: {epoch_duration:.4f} s")
        # print(f"average batch time: {batch_time:.4f} s")
        # validate(client1, client2, client3, client4, control_group,
        #          optimizer, optimizer_compare,
        #          test_loader, device, loss_function, epoch, best_acc, my_args)
        # for scheduler in scheduler_list:
        #     scheduler.step()
    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")
    # # 绘制训练过程的loss和acc曲线
    # log_file = os.path.join(my_args.logdir, 'mnist_log.csv')
    # plot_from_log(log_file, './pic', file_name='mnist_training_validation_loss_accuracy.png')


if __name__ == '__main__':
    main()
