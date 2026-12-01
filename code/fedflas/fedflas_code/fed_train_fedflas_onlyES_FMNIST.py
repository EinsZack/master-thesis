# 这是只用ES卸载，不采用Client做Fused路径训练的版本，会有更高的精度，但Client只做后半部分（全连接）
import argparse
import os
import time
from itertools import cycle

import torch
import torchvision
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.utils.data as data
from torch import optim
from torch.serialization import set_default_mmap_options

from tqdm import tqdm
from models.LeNet import LeNet
# from models.SplitLeNet import SplitLeNet_split, SplitLeNet_combine, SplitLeNet
# todo:修改1
# from models.SplitLeNet_12 import *
from models.SplitLeNet import *
from utils.log_grad_weight import *
from utils.utils import *
from data1 import dataSplit
from utils.fedserver_utils import *


# import torch.distributed as dist


def get_args():
    parser = argparse.ArgumentParser(description='CNN_Fused_Fed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据集路径
    parser.add_argument("--dataset_dir", type=str, default='./data',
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


def validate_multi(global_model, optimizer, es_list, scene,
                   test_loader, device, loss_function, epoch, best_acc, args):
    global_model.eval()

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    with torch.no_grad():
        for step, (x, y) in enumerate(test_loader):
            # indices = list(range(4))  # [0, 1, 2, ..., num_blocks-1]
            # random.shuffle(indices)  # 随机打乱索引
            x, y = x.to(device), y.to(device)
            path_list = path_split_for_fmnist(x)
            # 创建一个长度为4的空列表
            out_list = [None] * len(path_list)
            # 将切分好的path_list打乱，以增强模型鲁棒性
            # path_list = random.sample(path_list, len(path_list))
            out1 = global_model(path_list[0], [1, 0])
            out2 = es_list[0](path_list[1], [1, 0])
            out3 = es_list[1](path_list[2], [1, 0])
            out4 = es_list[2](path_list[3], [1, 0])

            # out_list[indices[0]] = global_model(path_list[indices[0]], [1, 0])
            # out_list[indices[1]] = es_list[0](path_list[indices[1]], [1, 0])
            # out_list[indices[2]] = es_list[1](path_list[indices[2]], [1, 0])
            # out_list[indices[3]] = es_list[2](path_list[indices[3]], [1, 0])

            top = torch.cat((out1, out2), dim=3)
            bottom = torch.cat((out3, out4), dim=3)
            # top = torch.cat((out_list[0], out_list[1]), dim=3)
            # bottom = torch.cat((out_list[2], out_list[3]), dim=3)
            x_fused = torch.cat((top, bottom), dim=2)
            y_pred_fused = global_model(x_fused, [0, 1])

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
    torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_fmnist_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_fmnist_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'fedflas_fmnist_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'fedflas_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def validate_single(global_model, optimizer, es_list, scene,
                    test_loader, device, loss_function, epoch, best_acc, args):
    global_model.eval()

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    # todo:这里和非onlyes的版本不一样，要用ES的前半段，Client的后半段

    with torch.no_grad():
        for step, (x, y) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)
            # y_pred_fused = global_model(x, [1, 1])
            midout = es_list[0](x, [1, 0])
            y_pred_fused = global_model(midout, [0, 1])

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
    torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_fmnist_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_fmnist_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'fedflas_fmnist_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'fedflas_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train(client_list, optimizer_list, es_list,
          train_loader, device, loss_function, epoch, num_epochs, args):
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()

    train_loss_list = []
    train_acc_list = []

    # 两个指标
    # loss_fused_meter = AverageMeter()
    # acc_fused_meter = AverageMeter()

    for client_id in range(len(client_list)):
        # # 两个指标
        loss_fused_meter = AverageMeter()
        acc_fused_meter = AverageMeter()

        client = client_list[client_id]
        loader = train_loader[client_id]
        optimizer = optimizer_list[client_id]

        for step, (x, y) in enumerate(loader):
            # 数据加载到GPU
            x, y = x.to(device), y.to(device)

            # 切分x
            path_list = path_split_for_cifar(x)

            out1 = client(path_list[0], [1, 0])
            out2 = es_list[0](path_list[1], [1, 0])
            out3 = es_list[1](path_list[2], [1, 0])
            out4 = es_list[2](path_list[3], [1, 0])
            top = torch.cat((out1, out2), dim=3)
            bottom = torch.cat((out3, out4), dim=3)
            x_fused = torch.cat((top, bottom), dim=2)
            # 计算预测值
            y_pred_fused = client(x_fused, [0, 1])
            loss_fused = loss_function(y_pred_fused, y)
            # 反向传播前清空梯度
            optimizer.zero_grad()
            # todo:还要清理234的梯度
            for param2, param3, param4 in zip(es_list[0].parameters(), es_list[1].parameters(),
                                              es_list[2].parameters()):
                param2.grad = None
                param3.grad = None
                param4.grad = None
            loss_fused.backward()
            # 梯度融合
            for param1, param2, param3, param4 in zip(client.split.parameters(),
                                                      es_list[0].split.parameters(),
                                                      es_list[1].split.parameters(),
                                                      es_list[2].split.parameters()):
                param1.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)

            # 更新参数
            optimizer.step()
            for es in es_list:
                es.load_state_dict(client.state_dict())

            running_loss_fused = loss_fused.item()  # 使用fused layer的loss
            pred_fused = y_pred_fused.argmax(dim=1)

            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(running_loss_fused, x.size(0))
            acc_fused_meter.update(correct_fused / x.size(0), x.size(0))

        print(
            f'Client {client_id} Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
        train_loss_list.append(loss_fused_meter.avg)
        train_acc_list.append(acc_fused_meter.avg)
    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {sum(train_loss_list) / len(train_loss_list):.4f} | Acc_avg: {sum(train_acc_list) / len(train_acc_list):.4f}')
    logfile = os.path.join(args.logdir, 'fedflas_fmnist_global_log.csv')
    with open(logfile, 'a') as f:
        f.write(
            f'{epoch},train,fedflas,{sum(train_loss_list) / len(train_loss_list)},{sum(train_acc_list) / len(train_acc_list)}\n')
    return client_list


def train_sync(client_list, es_list, optimizer_list, scene, es_optimizer_list,
               train_loader, device, loss_function, epoch, num_epochs, args,
               split_decision):
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()

    client_iters = [cycle(loader) for loader in train_loader]

    maxsteps = max(len(loader) for loader in train_loader)

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    # 模拟时都是激活3es，可以激活更多，使用更细粒度切分即可，本实验仅仅验证精度差异，理论上由于fusedlayer，分成多少份都是等同于原精度
    if scene == 1 or 2 or 3:
        # 只做一个聚合
        for step in range(maxsteps):
            total_gradients = {name: torch.zeros_like(param)
                               for name, param in es_list[0].split.named_parameters()}
            # 同时读取三个客户端数据
            batches = [next(it) for it in client_iters]
            midout_lsit = []
            for client, (x, y), optimizer in zip(client_list, batches, optimizer_list):

                x, y = x.to(device), y.to(device)
                # 切分x
                path_list = path_split_for_cifar(x)

                out1 = client(path_list[0], [1, 0])
                out2 = es_list[0](path_list[1], [1, 0])
                out3 = es_list[1](path_list[2], [1, 0])
                out4 = es_list[2](path_list[3], [1, 0])
                top = torch.cat((out1, out2), dim=3)
                bottom = torch.cat((out3, out4), dim=3)
                x_fused = torch.cat((top, bottom), dim=2)
                y_pred_fused = client(x_fused, [0, 1])
                loss_fused = loss_function(y_pred_fused, y)

                optimizer.zero_grad()
                for es_optimizer in es_optimizer_list:
                    es_optimizer.zero_grad()
                loss_fused.backward()
                # 客户端侧的梯度融合
                # todo:这里可能要修一下顺序，应当让es保留当前轮发生前的梯度，或者对每个client保存独立梯度
                for param1, param2, param3, param4 in zip(client.split.parameters(),
                                                          es_list[0].split.parameters(),
                                                          es_list[1].split.parameters(),
                                                          es_list[2].split.parameters()):
                    param1.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)
                # 客户端侧的参数更新
                optimizer.step()

                # 留存每个es的梯度
                # todo:后期要修就加上kahan sum
                with torch.no_grad():
                    # todo: 这里注释掉的是实际会运行的情况，但是在仿真中可以更简化的写，并不是真正需要拷贝client的梯度，es能独立收集梯度
                    # for es in es_list:
                    #     for name, param in es.split.named_parameters():
                    #         total_gradients[name] += param.grad  # 累加梯度
                    for name, param in client.split.named_parameters():
                        total_gradients[name] += param.grad  # 累加梯度

                running_loss_fused = loss_fused.item()  # 使用fused layer的loss
                pred_fused = y_pred_fused.argmax(dim=1)

                correct_fused = (pred_fused == y).sum().item()

                loss_fused_meter.update(running_loss_fused, x.size(0))
                acc_fused_meter.update(correct_fused / len(y), len(y))
            # 当所有客户端完成反向传播，此时es已经累加了所有客户端的训练梯度
            # 用留存的梯度更新es
            for es, es_optimizer in zip(es_list, es_optimizer_list):
                for name, param in es.split.named_parameters():
                    param.grad = total_gradients[name]
                es_optimizer.step()

    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
    logfile = os.path.join(args.logdir, f'fedflas_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')
    return client_list


def train_dist(client_list, es_list, optimizer_list, scene, es_optimizer_list,
               train_loader, device, loss_function, epoch, num_epochs, args):
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()

    client_iters = [cycle(loader) for loader in train_loader]

    maxsteps = max(len(loader) for loader in train_loader)

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    # 模拟时都是激活3es，可以激活更多，使用更细粒度切分即可，本实验仅仅验证精度差异，理论上由于fusedlayer，分成多少份都是等同于原精度
    if scene == 1 or 2 or 3:
        # 只做一个聚合
        for step in range(maxsteps):
            # 生成打乱的索引表
            indices = list(range(4))  # [0, 1, 2, ..., num_blocks-1]
            random.shuffle(indices)  # 随机打乱索引
            # total_gradients = {name: torch.zeros_like(param)
            #                    for name, param in es_list[0].split.named_parameters()}
            # 同时读取三个客户端数据
            batches = [next(it) for it in client_iters]
            # midout_lsit = []
            for client, (x, y), optimizer in zip(client_list, batches, optimizer_list):
                x, y = x.to(device), y.to(device)
                # 切分x
                # todo：这里改成切分FMINST
                # path_list = path_split_for_cifar(x)
                path_list = path_split_for_fmnist(x)

                # 根据打乱的索引进行路径卸载
                # 创建一个长度为4的空列表
                out_list = [None] * len(path_list)
                # todo:这里改为只用ES推理
                # out_list[indices[0]] = client(path_list[indices[0]], [1, 0])
                out_list[indices[0]] = es_list[0](path_list[indices[0]], [1, 0])
                out_list[indices[1]] = es_list[1](path_list[indices[1]], [1, 0])
                out_list[indices[2]] = es_list[2](path_list[indices[2]], [1, 0])
                out_list[indices[3]] = es_list[3](path_list[indices[3]], [1, 0])
                # 重新恢复到打乱前的顺序进行拼接
                top = torch.cat((out_list[0], out_list[1]), dim=3)
                bottom = torch.cat((out_list[2], out_list[3]), dim=3)
                x_fused = torch.cat((top, bottom), dim=2)

                # out1 = client(path_list[0], [1, 0])
                # out2 = es_list[0](path_list[1], [1, 0])
                # out3 = es_list[1](path_list[2], [1, 0])
                # out4 = es_list[2](path_list[3], [1, 0])
                # top = torch.cat((out1, out2), dim=3)
                # bottom = torch.cat((out3, out4), dim=3)
                # x_fused = torch.cat((top, bottom), dim=2)
                y_pred_fused = client(x_fused, [0, 1])
                loss_fused = loss_function(y_pred_fused, y)

                optimizer.zero_grad()
                loss_fused.backward()
                # 分布式方式不需要梯度融合，只用本地梯度更新
                # 客户端侧的参数更新
                optimizer.step()

                # with torch.no_grad():
                #     # todo: 这里注释掉的是实际会运行的情况，但是在仿真中可以更简化的写，并不是真正需要拷贝client的梯度，es能独立收集梯度
                #     # for es in es_list:
                #     #     for name, param in es.split.named_parameters():
                #     #         total_gradients[name] += param.grad  # 累加梯度
                #     for name, param in client.split.named_parameters():
                #         total_gradients[name] += param.grad  # 累加梯度

                running_loss_fused = loss_fused.item()  # 使用fused layer的loss
                pred_fused = y_pred_fused.argmax(dim=1)

                correct_fused = (pred_fused == y).sum().item()

                loss_fused_meter.update(running_loss_fused, x.size(0))
                acc_fused_meter.update(correct_fused / len(y), len(y))
            # 当所有客户端完成反向传播，此时es已经累加了所有客户端的训练梯度
            # es之间的梯度聚合，然后用聚合后梯度更新es
            # todo:这里用4个es
            for param1, param2, param3, param4 in zip(es_list[0].split.parameters(),
                                              es_list[1].split.parameters(),
                                              es_list[2].split.parameters(),
                                              es_list[3].split.parameters()):
                param1.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)
                param2.grad = param1.grad
                param3.grad = param1.grad
                param4.grad = param1.grad
            for es_optimizer in es_optimizer_list:
                es_optimizer.step()
                es_optimizer.zero_grad()

    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
    logfile = os.path.join(args.logdir, f'fedflas_fmnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')
    return client_list


def main():
    scene = 3  # 三种场景设置
    num_clients = 3
    num_es = 3
    if scene == 1:
        num_clients = 3
        num_es = 4
    elif scene == 2:
        num_clients = 5
        num_es = 3
    elif scene == 3:
        num_clients = 10
        num_es = 4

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
    # todo:这里改成了SplitLeNet
    global_model = SplitLeNet().to(device)

    for i in range(num_clients):
        client_list.append(SplitLeNet().to(device))
        optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
        client_list[i].load_state_dict(global_model.state_dict())
    for i in range(num_es):
        es_list.append(SplitLeNet().to(device))
        es_optimizer_list.append(optim.Adam(es_list[i].parameters(), lr=my_args.lr))
        es_list[i].load_state_dict(global_model.state_dict())

    # todo:这里改成读取fminst
    client_datasets = dataSplit.get_non_iid_split(
        dataset='fmnist',
        save_dir=f'data1/fmnist_scene{scene}',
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
    # 这里依然是用官方数据集，但换成FMNIST，并且正则化由于是单通道，改成0.5
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data',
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
        num_workers=2,  # 根据CPU核心数调整
        pin_memory=True,  # 启用内存锁页（GPU训练时建议开启）
        drop_last=False
    )

    # 定义损失函数和优化器
    loss_function = nn.CrossEntropyLoss()

    split_decision = [[0, 1], [11, 53]]

    total_duration = 0
    avg_batch_times = []
    # 训练模型
    for epoch in range(my_args.start_epoch, my_args.epochs + 1):
        # decision = get_decision()
        epoch_start_time = time.time()
        # client_list = train(client_list, optimizer_list, es_list,
        #                     client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        client_list = train_dist(client_list, es_list, optimizer_list, scene, es_optimizer_list,
                                 client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        # 每n轮进行一次模型聚合，然后更新所有client的模型，并validate
        if epoch % 1 == 0:
            global_model = aggregate_weights_fedflas(global_model, client_list, data_size, device, es_list)
            updata_model_fedflas(global_model, client_list, es_list)
            # validate_multi(global_model, optimizer_list[0], es_list, scene, test_loader, device, loss_function, epoch,
            #                best_acc, my_args)
            validate_single(global_model, optimizer_list[0], es_list, scene, test_loader, device, loss_function, epoch,
                            best_acc, my_args)

        epoch_duration = time.time() - epoch_start_time
        # batch_time = epoch_duration / len(train_loader)
        # avg_batch_times.append(batch_time)
        total_duration += epoch_duration
        print(f"epoch time: {epoch_duration:.4f} s")

    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")
    # # 绘制训练过程的loss和acc曲线
    # log_file = os.path.join(my_args.logdir, 'mnist_log.csv')
    # plot_from_log(log_file, './pic', file_name='mnist_training_validation_loss_accuracy.png')


if __name__ == '__main__':
    main()
