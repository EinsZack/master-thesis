import argparse
import os
import time

import torch
import torchvision
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.utils.data as data
from torch import optim

from tqdm import tqdm
from models.LeNet import LeNet
# from models.SplitLeNet import SplitLeNet_split, SplitLeNet_combine, SplitLeNet
from models.SplitLeNet import *
from utils.log_grad_weight import *
from utils.utils import *
from data1 import dataSplit
from utils.fedserver_utils import *
from itertools import cycle


# import torch.distributed as dist
data_dir = 2

def get_args():
    parser = argparse.ArgumentParser(description='CNN_Fused_Fed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据集路径
    parser.add_argument("--dataset_dir", type=str, default=f'./data{data_dir}',
                        help='dataset directory, you can change it to \'./data_cifar\'')
    # 训练设置
    # dataloader载入线程
    parser.add_argument('--num_workers', type=int, default=8, metavar='N',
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
    parser.add_argument('--logdir', type=str, default='./log/fmnistlog',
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
    torch.save(save_dict, os.path.join(args.ckptdir, f'mergesfl_fmnist_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'mergesfl_fmnist_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'mergesfl_fmnist_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'mergesfl_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,mergesfl,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train(client_list, es_list, optimizer_list, scene, es_optimizer_list,
          train_loader, device, loss_function, epoch, num_epochs, args,
          split_decision):
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()
    # es.load_state_dict(client_list[0].state_dict())

    # split_decision中第一个列表是设备的rank，第二个是路径划分的数量
    # 列表中的第一列是自己的rank和自己的本地划分数量
    device_rank, split_num = split_decision

    # 两个指标
    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    client_iters = [cycle(loader) for loader in train_loader]

    maxsteps = max(len(loader) for loader in train_loader)

    if scene == 1:
        # 只做一个聚合
        for step in range(maxsteps):
            # 同时读取三个客户端数据
            batches = [next(it) for it in client_iters]
            midout_lsit = []
            for client, (x, y) in zip(client_list, batches):
                x, y = x.to(device), y.to(device)
                midout_lsit.append(client(x, [1, 0]))
            # 将所有的batch在batch通道上叠加
            x_fused = torch.cat(midout_lsit, dim=0)
            y_pred_fused = es_list[0](x_fused, [0, 1])
            # 读取所有标签y，合并
            y = torch.cat([y for _, y in batches], dim=0).to(device)
            loss_fused = loss_function(y_pred_fused, y)
            for optimizer in optimizer_list:
                optimizer.zero_grad()
            es_optimizer_list[0].zero_grad()
            loss_fused.backward()
            es_optimizer_list[0].step()
            for optimizer in optimizer_list:
                optimizer.step()

            running_loss_fused = loss_fused.item()  # 使用fused layer的loss
            pred_fused = y_pred_fused.argmax(dim=1)

            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(running_loss_fused, x.size(0))
            acc_fused_meter.update(correct_fused / len(y), len(y))

    if scene == 2:
        # 5个客户端，两个es
        for step in range(maxsteps):
            batches = [next(it) for it in client_iters]
            midout_lsit = []
            for client, (x, y) in zip(client_list, batches):
                x, y = x.to(device), y.to(device)
                midout_lsit.append(client(x, [1, 0]))
            # 将所有的batch在batch通道上叠加
            x_fused1 = torch.cat(midout_lsit[0:2], dim=0)
            x_fused2 = torch.cat(midout_lsit[2:5], dim=0)
            y_pred_fused1 = es_list[0](x_fused1, [0, 1])
            y_pred_fused2 = es_list[1](x_fused2, [0, 1])
            y_pred_fused = torch.cat([y_pred_fused1, y_pred_fused2], dim=0)
            # 读取所有标签y，合并
            y = torch.cat([y for _, y in batches], dim=0).to(device)
            loss_fused = loss_function(y_pred_fused, y)
            for optimizer in optimizer_list:
                optimizer.zero_grad()
            es_optimizer_list[0].zero_grad()
            es_optimizer_list[1].zero_grad()
            loss_fused.backward()
            es_optimizer_list[0].step()
            es_optimizer_list[1].step()
            for optimizer in optimizer_list:
                optimizer.step()

            running_loss_fused = loss_fused.item()  # 使用fused layer的loss
            pred_fused = y_pred_fused.argmax(dim=1)

            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(running_loss_fused, x.size(0))
            acc_fused_meter.update(correct_fused / len(y), len(y))

    if scene == 3:
        for step in range(maxsteps):
            # 5个es，10个客户端
            batches = [next(it) for it in client_iters]
            midout_lsit = []
            for client, (x, y) in zip(client_list, batches):
                x, y = x.to(device), y.to(device)
                midout_lsit.append(client(x, [1, 0]))
            # 将所有的batch在batch通道上叠加
            x_fused1 = torch.cat(midout_lsit[0:2], dim=0)
            x_fused2 = torch.cat(midout_lsit[2:4], dim=0)
            x_fused3 = torch.cat(midout_lsit[4:6], dim=0)
            x_fused4 = torch.cat(midout_lsit[6:8], dim=0)
            x_fused5 = torch.cat(midout_lsit[8:10], dim=0)

            y_pred_fused1 = es_list[0](x_fused1, [0, 1])
            y_pred_fused2 = es_list[1](x_fused2, [0, 1])
            y_pred_fused3 = es_list[2](x_fused3, [0, 1])
            y_pred_fused4 = es_list[3](x_fused4, [0, 1])
            y_pred_fused5 = es_list[4](x_fused5, [0, 1])

            y_pred_fused = torch.cat([y_pred_fused1, y_pred_fused2, y_pred_fused3, y_pred_fused4, y_pred_fused5], dim=0)
            # 读取所有标签y，合并
            y = torch.cat([y for _, y in batches], dim=0).to(device)
            loss_fused = loss_function(y_pred_fused, y)
            for optimizer in optimizer_list:
                optimizer.zero_grad()
            es_optimizer_list[0].zero_grad()
            es_optimizer_list[1].zero_grad()
            loss_fused.backward()
            es_optimizer_list[0].step()
            es_optimizer_list[1].step()
            for optimizer in optimizer_list:
                optimizer.step()

            running_loss_fused = loss_fused.item()  # 使用fused layer的loss
            pred_fused = y_pred_fused.argmax(dim=1)

            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(running_loss_fused, x.size(0))
            acc_fused_meter.update(correct_fused / len(y), len(y))

    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')

    logfile = os.path.join(args.logdir, f'mergesfl_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,mergesfl,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')
    return client_list


def main():
    scene = 1  # 三种场景设置
    num_clients = 3
    num_es = 1
    if scene == 1:
        num_clients = 3
        num_es = 1
    elif scene == 2:
        num_clients = 5
        num_es = 2
    elif scene == 3:
        num_clients = 10
        num_es = 5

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
    es_list = []
    optimizer_list = []
    es_optimizer_list = []
    scheduler_list = []
    global_model = SplitLeNet().to(device)
    for i in range(num_clients):
        client_list.append(SplitLeNet().to(device))
        client_list[i].load_state_dict(global_model.state_dict())
        # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
        optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
        scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=50))
    for i in range(num_es):
        es_list.append(SplitLeNet().to(device))
        es_list[i].load_state_dict(global_model.state_dict())
        # es_optimizer_list.append(optim.Adam(es_list[i].parameters(), lr=my_args.lr))
        es_optimizer_list.append(optim.SGD(es_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
        scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(es_optimizer_list[i], T_max=50))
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
        dataset='fmnist',
        save_dir=f'data{data_dir}/fmnist_scene{scene}',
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
    test_dataset = torchvision.datasets.FashionMNIST(
        root=f'./data{data_dir}',
        train=False,  # 使用官方测试集
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.Resize((60, 60)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.5,), (0.5,))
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

    # 加载模型
    # if my_args.resume:  # 是否需要加载模型
    #     if os.path.isfile(my_args.resume):  # 是否是文件，是否存在
    #         print("===> Loading checkpoint from: {}".format(my_args.resume))
    #         checkpoint = torch.load(my_args.resume)  # 加载模型
    #         my_args.start_epoch = checkpoint['epoch'] + 1  # 读取当前轮数
    #         # client1.load_state_dict(checkpoint['client_state_dict'])
    #         # client2.load_state_dict(client1.state_dict())  # 同步
    #         # client3.load_state_dict(client1.state_dict())
    #         # client4.load_state_dict(client1.state_dict())
    #         # control_group.load_state_dict(checkpoint['control_state_dict'])
    #         # optimizer.load_state_dict(checkpoint['optimizer'])  # 读取各优化器参数
    #         # optimizer_compare.load_state_dict(checkpoint['optimizer_compare'])
    #         print("===> Loaded checkpoint: epoch {}".format(checkpoint['epoch']))
    #     else:  # 不存在ckpt
    #         print("===> No checkpoint is founded at {}.".format(my_args.resume))

    split_decision = [[0, 1], [11, 53]]

    total_duration = 0
    avg_batch_times = []
    # 训练模型
    for epoch in range(my_args.start_epoch, my_args.epochs + 1):
        # decision = get_decision()
        epoch_start_time = time.time()
        client_list = train(client_list, es_list, optimizer_list, scene, es_optimizer_list,
                            client_loaders, device, loss_function, epoch, my_args.epochs, my_args, split_decision)
        # 每n轮进行一次模型聚合，然后更新所有client的模型，并validate
        if epoch % 1 == 0:
            global_model = aggregate_weights_mergesfl(global_model, client_list, data_size, device, es_list, scene)
            updata_model_mergesfl(global_model, client_list, es_list)
            validate(global_model, optimizer_list[0], scene, test_loader, device, loss_function, epoch, best_acc, my_args)
        epoch_duration = time.time() - epoch_start_time
        # batch_time = epoch_duration / len(train_loader)
        # avg_batch_times.append(batch_time)
        total_duration += epoch_duration
        print(f"epoch time: {epoch_duration:.4f} s")
        # print(f"average batch time: {batch_time:.4f} s")
        # validate(client1, client2, client3, client4, control_group,
        #          optimizer, optimizer_compare,
        #          test_loader, device, loss_function, epoch, best_acc, my_args)
        # 更新学习率
        for scheduler in scheduler_list:
            scheduler.step()
    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")
    # # 绘制训练过程的loss和acc曲线
    # log_file = os.path.join(my_args.logdir, 'mnist_log.csv')
    # plot_from_log(log_file, './pic', file_name='mnist_training_validation_loss_accuracy.png')


if __name__ == '__main__':
    main()
