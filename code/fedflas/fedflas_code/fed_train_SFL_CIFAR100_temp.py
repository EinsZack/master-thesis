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
from models.MobileNet124 import *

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
    parser.add_argument('--logdir', type=str, default='./log/cifar100log',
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
            y_pred_fused = global_model(x, [1, 1, 1])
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
    torch.save(save_dict, os.path.join(args.ckptdir, f'sfl_cifar100_global_scene{scene}_checkpoint.pth'))

    # 如果当前的融合层准确率高于之前记录的最佳准确率，则保存为新的最佳检查点
    if best_acc[0] is None or avg_acc_fused > best_acc[0]:
        torch.save(save_dict, os.path.join(args.ckptdir, f'sfl_cifar100_best_scene{scene}_checkpoint.pth'))
        best_acc[0] = avg_acc_fused
        with open(os.path.join(args.logdir, f'sfl_cifar100_best_scene{scene}_checkpoint.json'), 'w') as f:
            f.write('best epoch:' + str(epoch) + '\n')
            f.write(f'best acc:{best_acc[0]:.4f}, best loss:{loss_fused_meter.avg:.4f}\n')

    print(f'Validation | Loss_avg: {loss_fused_meter.avg:.4f} | Acc_avg: {avg_acc_fused:.4f}')
    # 记录日志
    logfile = os.path.join(args.logdir, f'sfl_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(f'{epoch},validation,fsl,{loss_fused_meter.avg},{acc_fused_meter.avg}\n')


def train(client_list, es, optimizer_list, scene,
          train_loader, device, loss_function, epoch, num_epochs, args,
          split_decision):
    for client in client_list:
        client.train()
    es.train()
    # es.load_state_dict(client_list[0].state_dict())

    # split_decision中第一个列表是设备的rank，第二个是路径划分的数量
    # 列表中的第一列是自己的rank和自己的本地划分数量
    device_rank, split_num = split_decision

    train_loss_list = []
    train_acc_list = []

    for client_id in range(len(client_list)):
        # 两个指标
        loss_fused_meter = AverageMeter()
        acc_fused_meter = AverageMeter()

        client = client_list[client_id]
        loader = train_loader[client_id]
        optimizer = optimizer_list[client_id]

        es.load_state_dict(client.state_dict())

        for step, (x, y) in enumerate(loader):
            indices = list(range(2))  # [0, 1, 2, ..., num_blocks-1]
            random.shuffle(indices)  # 随机打乱索引
            # 数据加载到GPU
            x, y = x.to(device), y.to(device)

            # """SFL策略"""
            # 本地计算
            cutout = client(x, [1, 0, 0])
            # # 路径划分
            paths_lst = path_split_batch(cutout, split_num)

            out_list = [None] * 2
            # out1 = client(paths_lst[0], [1, 0])
            # out2 = es(paths_lst[1], [1, 0])
            out_list[indices[0]] = client(paths_lst[indices[0]], [0, 1, 0])
            out_list[indices[1]] = es(paths_lst[indices[1]], [0, 1, 0])

            # 在通道维度上拼接
            # x_fused = torch.cat((out1, out2), dim=0)
            x_fused = torch.cat((out_list[0], out_list[1]), dim=0)
            # 计算预测值
            y_pred_fused = client(x_fused, [0, 0, 1])
            loss_fused = loss_function(y_pred_fused, y)
            # 反向传播前清空梯度
            optimizer.zero_grad()
            # todo:还要清理234的梯度
            for param2 in es.parameters():
                param2.grad = None
            loss_fused.backward()
            # 梯度融合
            for param1, param2 in zip(client.split.parameters(),
                                      es.split.parameters()):
                # param1.grad = kahan_sum([param1.grad, param2.grad, param3.grad, param4.grad], device)
                param1.grad = param1.grad + param2.grad
            # 更新参数
            optimizer.step()

            # 同步参数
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
    logfile = os.path.join(args.logdir, f'sfl_cifar100_global_scene{scene}_log.csv')
    with open(logfile, 'a') as f:
        f.write(
            f'{epoch},train,fsl,{sum(train_loss_list) / len(train_loss_list)},{sum(train_acc_list) / len(train_acc_list)}\n')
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
    global_model = MobileNet(alpha=1.0, num_classes=100).to(device)
    if scene == 1:
        for i in range(3):
            client_list.append(MobileNet(alpha=1.0, num_classes=100).to(device))
            optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
    elif scene == 2:
        for i in range(5):
            client_list.append(MobileNet(alpha=1.0, num_classes=100).to(device))
            optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
    elif scene == 3:
        for i in range(10):
            client_list.append(MobileNet(alpha=1.0, num_classes=100).to(device))
            optimizer_list.append(optim.Adam(client_list[i].parameters(), lr=my_args.lr))
    es = MobileNet(alpha=1.0, num_classes=100).to(device)
    for c in client_list:
        c.load_state_dict(global_model.state_dict())
    es.load_state_dict(global_model.state_dict())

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
        dataset='cifar100',
        save_dir=f'./data{data_dir}/cifar100_scene{scene}',
        num_clients=num_clients,
    )
    client_loaders = [
        data.DataLoader(
            ds,
            batch_size=64,
            shuffle=True,
            num_workers=4,  # 根据CPU核心数调整
            pin_memory=True,  # 启用内存锁页（GPU训练时建议开启）
            drop_last=True
        ) for ds in client_datasets
    ]
    data_size = [len(ds) for ds in client_datasets]

    # 验证集，也是测试集
    test_dataset = torchvision.datasets.CIFAR100(
        root=f'./data{data_dir}',
        train=False,  # 使用官方测试集
        download=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.Resize((149, 149)),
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
        num_workers=2,  # 根据CPU核心数调整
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
        client_list = train(client_list, es, optimizer_list, scene,
                            client_loaders, device, loss_function, epoch, my_args.epochs, my_args, split_decision)
        # 每n轮进行一次模型聚合，然后更新所有client的模型，并validate
        if epoch % 1 == 0:
            global_model = aggregate_weights_fedavg(global_model, client_list, data_size, device)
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
    total_avg_batch_time = sum(avg_batch_times) / len(avg_batch_times)
    print(f"avg batch time: {total_avg_batch_time:.4f} s")
    print(f"avg epoch time: {total_duration / my_args.epochs:.4f} s")
    print(f"total time: {total_duration:.4f} s")
    # # 绘制训练过程的loss和acc曲线
    # log_file = os.path.join(my_args.logdir, 'mnist_log.csv')
    # plot_from_log(log_file, './pic', file_name='mnist_training_validation_loss_accuracy.png')


if __name__ == '__main__':
    main()
