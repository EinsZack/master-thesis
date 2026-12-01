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
from models.SplitLeNet_32 import *
from utils.log_grad_weight import *
from utils.utils import *
from data1 import dataSplit
from utils.fedserver_utils import *

# --- 原始 LeNet (用于参考) ---
# 输入: 1x28x28 -> Conv1(5, 5x5) -> 5x24x24 -> Pool(2) -> 5x12x12
# -> Conv2(10, 5x5) -> 10x8x8 -> Pool(2) -> 10x4x4 (即 160 个特征)

class LeNet_Client(nn.Module):
    """
    Client端模型：负责特征提取
    包含层：Conv1, Pool1, Conv2, Pool2
    """
    def __init__(self):
        super(LeNet_Client, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.pool2 = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.relu(x)
        # 展平，输出维度为 (Batch_Size, 160)
        x = x.view(x.size(0), -1)
        return x

class LeNet_Server(nn.Module):
    """
    Server端模型：负责后续分类
    包含层：Linear1, Linear2, Linear3
    """
    def __init__(self):
        super(LeNet_Server, self).__init__()
        # Client输出是 64*12*12 = 160
        self.linear1 = nn.Linear(12*12*64, 128)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        return x

class LeNet_Aux(nn.Module):
    """
    辅助网络 (Auxiliary Network)：用于LocFedSplit在本地计算Loss
    设计原则：尽量轻量，但要有一定的拟合能力。
    这里设计为两层全连接，比Server端稍微简单一点，或者保持一致。
    """
    def __init__(self):
        super(LeNet_Aux, self).__init__()
        # 输入维度必须与 Client 输出一致 (160)
        self.aux_fc1 = nn.Linear(12*12*64, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.aux_fc1(x)
        x = self.relu(x)
        x = self.aux_fc2(x)
        return x

def get_args():
    parser = argparse.ArgumentParser(description='CNN_Fused_Fed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # 数据集路径
    parser.add_argument("--dataset_dir", type=str, default='./data',
                        help='dataset directory, you can change it to \'./data_xx\'')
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
    parser.add_argument('--logdir', type=str, default='./log/mnistlog',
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
    torch.save(save_dict, os.path.join(args.ckptdir, f'fedavg_mnist_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'fedavg_mnist_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'fedavg_mnist_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'fedavg_mnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fedavg,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train(client_list, optimizer_list, scene,
          train_loader, device, loss_function, epoch, num_epochs, args):
    for client in client_list:
        client.train()

    train_loss_list = []
    train_acc_list = []

    loss_fused_meter = AverageMeter()
    acc_fused_meter = AverageMeter()

    for client_id in range(len(client_list)):

        client = client_list[client_id]
        loader = train_loader[client_id]
        optimizer = optimizer_list[client_id]

        for step, (x, y) in enumerate(loader):
            # 数据加载到GPU
            x, y = x.to(device), y.to(device)

            y_pred_fused = client(x, [1, 1])
            # 计算预测值
            loss_fused = loss_function(y_pred_fused, y)
            # 反向传播前清空梯度
            optimizer.zero_grad()
            loss_fused.backward()
            # 更新参数
            optimizer.step()

            running_loss_fused = loss_fused.item()  # 使用fused layer的loss
            pred_fused = y_pred_fused.argmax(dim=1)

            correct_fused = (pred_fused == y).sum().item()

            loss_fused_meter.update(running_loss_fused, x.size(0))
            acc_fused_meter.update(correct_fused / x.size(0), x.size(0))

        print(
            f'Client {client_id} Epoch {epoch}/{num_epochs} | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {acc_fused_meter.avg:.4f}')
        train_loss_list.append(loss_fused_meter.avg)
        train_acc_list.append(acc_fused_meter.avg)
    print(f'Epoch {epoch}/{num_epochs} | Loss_avg: {sum(train_loss_list) / len(train_loss_list):.4f} | Acc_avg: {sum(train_acc_list) / len(train_acc_list):.4f}')
    logfile = os.path.join(args.logdir, f'fedavg_mnist_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},train,fedavg,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')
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
    global_model = SplitLeNet().to(device)
    if scene == 1:
        for i in range(3):
            client_list.append(SplitLeNet().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=60))
    elif scene == 2:
        for i in range(5):
            client_list.append(SplitLeNet().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=60))
    elif scene == 3:
        for i in range(10):
            client_list.append(SplitLeNet().to(device))
            # optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
            optimizer_list.append(optim.SGD(client_list[i].parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4))
            scheduler_list.append(optim.lr_scheduler.CosineAnnealingLR(optimizer_list[i], T_max=60))
    es = SplitLeNet().to(device)
    for c in client_list:
        c.load_state_dict(global_model.state_dict())
    es.load_state_dict(global_model.state_dict())

    client_datasets = dataSplit.get_non_iid_split(
        dataset='mnist',
        save_dir=f'data2/mnist_scene{scene}',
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
    test_dataset = torchvision.datasets.MNIST(
        root='./data2',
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

    total_duration = 0
    avg_batch_times = []
    # 训练模型
    for epoch in range(my_args.start_epoch, my_args.epochs + 1):
        # decision = get_decision()
        epoch_start_time = time.time()
        client_list = train(client_list, optimizer_list, scene,
                            client_loaders, device, loss_function, epoch, my_args.epochs, my_args)
        # 每n轮进行一次模型聚合，然后更新所有client的模型，并validate
        if epoch % 1 == 0:
            global_model = aggregate_weights_fedavg(global_model, client_list, data_size, device)
            updata_model(global_model, client_list)
            validate(global_model, optimizer_list[0], scene,test_loader, device, loss_function, epoch, best_acc, my_args)
        epoch_duration = time.time() - epoch_start_time
        # batch_time = epoch_duration / len(train_loader)
        # avg_batch_times.append(batch_time)
        total_duration += epoch_duration
        print(f"epoch time: {epoch_duration:.4f} s")
        for scheduler in scheduler_list:
            scheduler.step()

    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")


if __name__ == '__main__':
    main()
