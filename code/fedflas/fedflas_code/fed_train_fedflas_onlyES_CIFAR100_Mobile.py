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
from models.SplitLeNet_12_100 import *
# from models.SplitLeNet import *
from utils.log_grad_weight import *
from utils.utils import *
from data1 import dataSplit
from utils.fedserver_utils import *
# from models.SplitMobile import *
# from models.MobileNet124 import *
# from models.MobileNetGN import *

data_dir = 1

# import torch.distributed as dist
class GradientStorage:
    def __init__(self, num_clients, es_model, device):
        self.num_clients = num_clients
        self.device = device
        # Initialize gradient storage for each client
        self.client_grads = {i: [None for _ in es_model.parameters()] for i in range(num_clients)}

    def store_gradients(self, client_idx, grads):
        """Store gradients for a specific client."""
        for i, grad in enumerate(grads):
            self.client_grads[client_idx][i] = grad.clone().detach() if grad is not None else None

    def get_gradients(self, client_idx):
        """Retrieve gradients for a specific client."""
        return self.client_grads[client_idx]

    def clear_gradients(self):
        """Clear all stored gradients."""
        self.client_grads = {i: [None for _ in range(len(self.client_grads[i]))] for i in range(self.num_clients)}


def get_args():
    parser = argparse.ArgumentParser(description='CNN_Fused_Fed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据集路径
    parser.add_argument("--dataset_dir", type=str, default='./data2',
                        help='dataset directory, you can change it to \'./data_xx\'')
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
    parser.add_argument('--logdir', type=str, default='./log/cifar100log',
                        help='target log directory')
    # 保存模型ckpt的文件夹
    parser.add_argument('--ckptdir', type=str, default='./ckpt',
                        help='target log directory')
    # 设置随机数种子以复现
    parser.add_argument('--seed', type=int, default=443, metavar='S',
                        help='random seed (default: 443)')
    # 加载最近训练的模型并继续训练
    parser.add_argument('--resume', type=str, default='./ckpt/cifar100_latest_checkpoint.pth',
                        help='load model from a .pth file')
    # # 加载最优模型进行测试
    # parser.add_argument('--resume', type=str, default='./ckpt/cifar100_best_checkpoint.pth',
    #                     help='load model from a .pth file')

    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.0002)')

    return parser.parse_args()



def validate_es(global_model, optimizer, es_list, scene,
                test_loader, device, loss_function, epoch, best_acc, args):
    global_model.eval()
    for es in es_list:
        es.eval()

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()
    # export_model_parameters(global_model, 'es_infunc_model.txt', max_elements=100)
    with torch.no_grad():
        for step, (x, y) in enumerate(test_loader):
            # indices = list(range(4))  # [0, 1, 2, ..., num_blocks-1]
            # random.shuffle(indices)  # 随机打乱索引
            x, y = x.to(device), y.to(device)

            # midout = global_model(x, [1, 0, 0])
            # esout = es_list[0](midout, [0, 1, 0])
            # y_pred_fused = global_model(esout, [0, 0, 1])
            # 用ES辅助
            # midout = global_model(x, [1, 0, 0])
            path_list = path_split_for_cifar(x)
            out1 = es_list[0](path_list[0], [1, 0])
            out2 = es_list[1](path_list[1], [1, 0])
            out3 = es_list[2](path_list[2], [1, 0])
            out4 = es_list[3](path_list[3], [1, 0])
            # 聚合
            top = torch.cat((out1, out2), dim=3)
            bottom = torch.cat((out3, out4), dim=3)
            x_fused = torch.cat((top, bottom), dim=2)
            # 全连接层
            y_pred_fused = global_model(x_fused, [0, 1])

            loss_fused = loss_function(y_pred_fused, y)
            pred_fused = y_pred_fused.argmax(dim=1)
            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(loss_fused.item(), x.size(0))
            acc_fused_meter.update(correct_fused / x.size(0), x.size(0))
    avg_acc_fused = acc_fused_meter.avg

    # print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    save_dict = {
        'epoch': epoch,
        'global_state_dict': global_model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    # 保存最新的检查点
    torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_cifar100_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'fedflas_cifar100_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'fedflas_cifar100_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'fedflas_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train_dist(client_list, es_list, optimizer_list, scene, es_optimizer_list,
               train_loader, device, loss_function, epoch, num_epochs, args):
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()
    # control_group.train()

    # client_iters = [iter(loader) for loader in train_loader]
    client_iters = [cycle(loader) for loader in train_loader]
    maxsteps = max(len(loader) for loader in train_loader)

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    # Initialize gradient storage for each ES
    gradient_storages = [GradientStorage(len(client_list), es, device) for es in es_list]  # 创建每个ES的梯度存储器

    # 模拟时都是激活3es，可以激活更多，使用更细粒度切分即可，本实验仅仅验证精度差异，理论上由于fusedlayer，分成多少份都是等同于原精度
    if scene == 1 or 2 or 3:
        # 只做一个聚合
        # 用tqdm做进度条
        with tqdm(total=maxsteps, desc=f'Epoch {epoch}/{num_epochs}', unit='batch') as pbar:
            for step in range(maxsteps):
                # 生成打乱的索引表
                # indices = list(range(4))  # [0, 1, 2, ..., num_blocks-1]
                # random.shuffle(indices)  # 随机打乱索引，用于乱序分配路径，提高鲁棒性
                # 同时读取三个客户端数据
                batches = []
                for i in range(len(client_iters)):
                    # try:
                    batch = next(client_iters[i])
                    # except StopIteration:
                    #     # 重新创建迭代器并重新取 batch
                    #     client_iters[i] = iter(train_loader[i])
                    #     batch = next(client_iters[i])
                    batches.append(batch)

                for idx in range(len(client_list)):
                    client = client_list[idx]
                    optimizer = optimizer_list[idx]

                    x, y = batches[idx]

                    # Clear gradients for all ESs and client
                    optimizer.zero_grad()
                    for es_optimizer in es_optimizer_list:
                        es_optimizer.zero_grad()

                    x, y = x.to(device), y.to(device)
                    # 本地推理
                    # mid = client(x, [1, 0, 0])
                    # pathsplit
                    path_list = path_split_for_cifar(x)
                    # 根据打乱的索引进行路径卸载
                    # 创建一个长度为4的空列表
                    out_list = [None] * len(path_list)
                    # todo:这里改为只用ES推理
                    # out_list[indices[0]] = client(path_list[indices[0]], [1, 0])
                    out_list[0] = es_list[0](path_list[0], [1, 0])
                    out_list[1] = es_list[1](path_list[1], [1, 0])
                    out_list[2] = es_list[2](path_list[2], [1, 0])
                    out_list[3] = es_list[3](path_list[3], [1, 0])
                    # 重新恢复到打乱前的顺序进行拼接
                    top = torch.cat((out_list[0], out_list[1]), dim=3)
                    bottom = torch.cat((out_list[2], out_list[3]), dim=3)
                    x_fused = torch.cat((top, bottom), dim=2)
                    # 进行全连接层
                    y_pred_fused = client(x_fused, [0, 1])
                    loss_fused = loss_function(y_pred_fused, y)
                    loss_fused.backward()  # 应该会获得local和combine的梯度

                    # 客户端侧的参数更新
                    # 存储对应客户端的梯度
                    for es_idx, storage in enumerate(gradient_storages):
                        grads = [param.grad for param in es_list[es_idx].split.parameters()]
                        storage.store_gradients(idx, grads)
                    # 客户端回收每个es的梯度，进行本地更新
                    # todo:这里用4个es保存的对应每个客户端的推理梯度，这个需要分开存储，目前尚未实现
                    for paramC, param1, param2, param3, param4 in zip(client.split.parameters(),
                                                                      es_list[0].split.parameters(),
                                                                      es_list[1].split.parameters(),
                                                                      es_list[2].split.parameters(),
                                                                      es_list[3].split.parameters()):
                        paramC.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)
                    optimizer.step()

                    running_loss_fused = loss_fused.item()  # 使用fused layer的loss
                    pred_fused = y_pred_fused.argmax(dim=1)
                    correct_fused = (pred_fused == y).sum().item()
                    loss_fused_meter.update(running_loss_fused, x.size(0))
                    acc_fused_meter.update(correct_fused / len(y), len(y))
                # 当所有客户端完成反向传播，此时es已经累加了所有客户端的训练梯度
                # es之间进行梯度共享，用共享的梯度加和，然后用加和后的梯度更新es
                for es in es_list:
                    for param in es.split.parameters():
                        param.grad = None  # Clear existing gradients
                # 对每个ES的梯度存储器进行梯度聚合
                for param_idx, (param1, param2, param3, param4) in enumerate(zip(es_list[0].split.parameters(),
                                                                                 es_list[1].split.parameters(),
                                                                                 es_list[2].split.parameters(),
                                                                                 es_list[3].split.parameters())):
                    grads = []
                    for es_idx, storage in enumerate(gradient_storages):
                        client_grads_list = [storage.get_gradients(c_idx) for c_idx in range(len(client_list))]
                        for client_grads in client_grads_list:
                            if client_grads[param_idx] is not None:
                                grads.append(client_grads[param_idx])
                    if grads:
                        summed_grad = kahan_sum(grads, device)
                        param1.grad = summed_grad
                        param2.grad = summed_grad
                        param3.grad = summed_grad
                        param4.grad = summed_grad

                # Update ES parameters and clear gradients
                for es_optimizer in es_optimizer_list:
                    es_optimizer.step()
                    es_optimizer.zero_grad()
                for storage in gradient_storages:
                    storage.clear_gradients()
                pbar.set_postfix(
                    {'loss': loss_fused_meter.avg, 'acc': acc_fused_meter.avg})
                pbar.update(1)
    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
    logfile = os.path.join(args.logdir, f'fedflas_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,fedflas,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')
    # return client_list


def validate_nosharing(global_model, optimizer, es_list, scene,
                       test_loader, device, loss_function, epoch, best_acc, args):
    global_model.eval()
    for es in es_list:
        es.eval()

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()
    # export_model_parameters(global_model, 'es_infunc_model.txt', max_elements=100)
    with torch.no_grad():
        for step, (x, y) in enumerate(test_loader):
            x, y = x.to(device), y.to(device)

            path_list = path_split_for_cifar(x)
            out1 = es_list[0](path_list[0], [1, 0])
            out2 = es_list[1](path_list[1], [1, 0])
            out3 = es_list[2](path_list[2], [1, 0])
            out4 = es_list[3](path_list[3], [1, 0])
            # 聚合
            top = torch.cat((out1, out2), dim=3)
            bottom = torch.cat((out3, out4), dim=3)
            x_fused = torch.cat((top, bottom), dim=2)
            # 全连接层
            y_pred_fused = global_model(x_fused, [0, 1])

            loss_fused = loss_function(y_pred_fused, y)
            pred_fused = y_pred_fused.argmax(dim=1)
            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(loss_fused.item(), x.size(0))
            acc_fused_meter.update(correct_fused / x.size(0), x.size(0))
    avg_acc_fused = acc_fused_meter.avg

    # print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    save_dict = {
        'epoch': epoch,
        'global_state_dict': global_model.state_dict(),
        'optimizer': optimizer.state_dict(),
    }
    # 保存最新的检查点
    torch.save(save_dict, os.path.join(args.ckptdir, f'fedflasNoShare_cifar100_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'fedflasNoShare_cifar100_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'fedflasNoShare_cifar100_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')
    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'fedflasNoShare_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fedflasNoshare,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train_nosharing(client_list, es_list, optimizer_list, scene, es_optimizer_list,
                    train_loader, device, loss_function, epoch, num_epochs, args):
    '''
    用于训练无梯度共享帮助下的FedFlas，用于对比验证Fused-Layer的无损性和梯度共享机制的有效性
    '''
    for client in client_list:
        client.train()
    for es in es_list:
        es.train()
    # control_group.train()

    # client_iters = [iter(loader) for loader in train_loader]
    client_iters = [cycle(loader) for loader in train_loader]
    maxsteps = max(len(loader) for loader in train_loader)

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    # 模拟时都是激活3es，可以激活更多，使用更细粒度切分即可，本实验仅仅验证精度差异，理论上由于fusedlayer，分成多少份都是等同于原精度
    if scene == 1 or 2 or 3:
        # 只做一个聚合
        # 用tqdm做进度条
        with tqdm(total=maxsteps, desc=f'Epoch {epoch}/{num_epochs}', unit='batch') as pbar:
            for step in range(maxsteps):
                batches = []
                for i in range(len(client_iters)):
                    batch = next(client_iters[i])
                    batches.append(batch)
                for idx in range(len(client_list)):
                    client = client_list[idx]
                    optimizer = optimizer_list[idx]
                    x, y = batches[idx]
                    x, y = x.to(device), y.to(device)
                    path_list = path_split_for_cifar(x)
                    out_list = [None] * len(path_list)
                    for i in range(len(es_list)):
                        es_list[i].load_state_dict(client.state_dict(), strict=False)

                    out_list[0] = es_list[0](path_list[0], [1, 0])
                    out_list[1] = es_list[1](path_list[1], [1, 0])
                    out_list[2] = es_list[2](path_list[2], [1, 0])
                    out_list[3] = es_list[3](path_list[3], [1, 0])
                    # 进行拼接
                    top = torch.cat((out_list[0], out_list[1]), dim=3)
                    bottom = torch.cat((out_list[2], out_list[3]), dim=3)
                    x_fused = torch.cat((top, bottom), dim=2)
                    # 进行全连接层
                    y_pred_fused = client(x_fused, [0, 1])
                    loss_fused = loss_function(y_pred_fused, y)
                    loss_fused.backward()  # 应该会获得local和combine的梯度
                    # 客户端侧的参数更新
                    for paramC, param1, param2, param3, param4 in zip(client.split.parameters(),
                                                                      es_list[0].split.parameters(),
                                                                      es_list[1].split.parameters(),
                                                                      es_list[2].split.parameters(),
                                                                      es_list[3].split.parameters()):
                        paramC.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)
                    optimizer.step()

                    running_loss_fused = loss_fused.item()  # 使用fused layer的loss
                    pred_fused = y_pred_fused.argmax(dim=1)
                    correct_fused = (pred_fused == y).sum().item()
                    loss_fused_meter.update(running_loss_fused, x.size(0))
                    acc_fused_meter.update(correct_fused / len(y), len(y))

                    # Clear gradients for all ESs and client
                    optimizer.zero_grad()
                    for es_optimizer in es_optimizer_list:
                        es_optimizer.zero_grad()
                    # 在没有梯度共享的情况下，直接使用每个客户端对应的模型参数，也就是帮client1算的时候就用client1的模型参数，帮client2算的时候就用client2的模型参数
                    # 所以需要让ES独立维护每个客户端在ES侧的模型参数，按照客户端来调用
                pbar.set_postfix(
                    {'loss': loss_fused_meter.avg, 'acc': acc_fused_meter.avg})
                pbar.update(1)
    print(
        f'Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
    logfile = os.path.join(args.logdir, f'fedflasNoShare_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,fedflasNoShare,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def main():
    scene = 3  # 三种场景设置
    num_clients = 3
    num_es = 3
    if scene == 1:
        num_clients = 3
        num_es = 4
    elif scene == 2:
        num_clients = 5
        num_es = 4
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
    scheduler_list = []

    # todo:这里改成了SplitLeNet
    global_model = SplitLeNet12().to(device)

    for i in range(num_clients):
        client = SplitLeNet12().to(device)
        client.load_state_dict(global_model.state_dict())
        client_list.append(client)
        # optimizer_list.append(optim.Adam(client.parameters(), lr=my_args.lr))
        # optimizer_list.append(optim.SGD(client.parameters(), lr=my_args.lr, momentum=0.9, weight_decay=1e-4))
        optimizer_list.append(optim.SGD(client.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
        scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=50))
    for i in range(num_es):
        es = SplitLeNet12().to(device)
        es.load_state_dict(global_model.state_dict())
        es_list.append(es)
        es_optimizer_list.append(optim.SGD(es.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
        scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(es_optimizer_list[i], T_max=50))


    client_datasets = dataSplit.get_non_iid_split(
        dataset='cifar100',
        save_dir=f'data{data_dir}/cifar100_scene{scene}',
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

    # 验证集
    test_dataset = torchvision.datasets.CIFAR100(
        root=f'./data{data_dir}',
        train=False,  # 使用官方测试集
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.Resize(60),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=(0.5071, 0.4865, 0.4409),
                std=(0.2673, 0.2564, 0.2761)
            )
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
        epoch_start_time = time.time()
        train_dist(client_list, es_list, optimizer_list, scene, es_optimizer_list,
                   client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        # train_nosharing(client_list, es_list, optimizer_list, scene, es_optimizer_list,
        #                 client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        if epoch % 1 == 0:
            aggregate_weights_fedflas_mobile(global_model, client_list, data_size, device, es_list)
            # aggregate_weights_fedflas_noshare(global_model, client_list, data_size, device)
            updata_model_fedflas_mobile(global_model, client_list, es_list)
            # updata_model_fedflas_noshare(global_model, client_list, es_list)
            validate_es(global_model, optimizer_list[0], es_list, scene, test_loader, device, loss_function, epoch,
                        best_acc, my_args)
            # validate_nosharing(global_model, optimizer_list[0], es_list, scene, test_loader, device, loss_function,
            #                    epoch, best_acc, my_args)

        epoch_duration = time.time() - epoch_start_time
        total_duration += epoch_duration
        print(f"epoch time: {epoch_duration:.4f} s")
        # 更新学习率
        for scheduler in scheduler_list:
            scheduler.step()

    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")


if __name__ == '__main__':
    main()
