import os
import random
import struct

import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.nn import init
import torch.distributed as dist


def init_parameters(net):
    """
    初始化模型参数
    :param net: 模型
    :return: None
    """
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            init.constant_(m.weight, 1)
            init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            init.xavier_normal_(m.weight)
            init.constant_(m.bias, 0)


def set_random_seed(seed):
    """
    设置随机种子
    :param seed: 随机种子
    :return: None
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 让模型使用相同的卷积核（不去通过选择的方法来提升模型的训练速度），牺牲训练速度以换取模型的可复现性
    # 一般不追求高精度和复现不使用
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


def path_split(layer):
    path_lst = []

    # 先横切，再竖切
    ly_b = layer[:, :, 0:20, 0:20]
    ly_c = layer[:, :, 0:20, 8:28]
    ly_d = layer[:, :, 8:28, 0:20]
    ly_e = layer[:, :, 8:28, 8:28]

    path_lst.append(ly_b)
    path_lst.append(ly_c)
    path_lst.append(ly_d)
    path_lst.append(ly_e)

    return path_lst

def path_mobilenet(layer):
    path_list = []
    ly_b = layer[:, :, 0:76, 0:76]
    ly_c = layer[:, :, 0:76, 48:124]
    ly_d = layer[:, :, 48:124, 0:76]
    ly_e = layer[:, :, 48:124, 48:124]
    # ly_c = layer[:, :, 0:20, 8:28]
    # ly_d = layer[:, :, 8:28, 0:20]
    # ly_e = layer[:, :, 8:28, 8:28]
    path_list.append(ly_b)
    path_list.append(ly_c)
    path_list.append(ly_d)
    path_list.append(ly_e)
    return path_list

def path_split_batch(layer, batch_num_list):
    # 之前是在2D平面进行切分，这种是沿着batch维度进行切分
    path_lst = []
    # 先检查通道数是否匹配，即tunnel_num_list求和是否等于layer.shape[1]
    if sum(batch_num_list) != layer.shape[0]:
        raise ValueError("batch数不匹配！")
    # 根据列表进行分割
    cursor = 0
    for num in batch_num_list:
        path_lst.append(layer[cursor:cursor + num, :, :, :])
        cursor += num
    return path_lst

def path_split_channel(layer, channel_num_list):
    # 之前是在2D平面进行切分，这种是沿着通道维度进行切分
    path_lst = []
    # 先检查通道数是否匹配，即tunnel_num_list求和是否等于layer.shape[1]
    if sum(channel_num_list) != layer.shape[1]:
        raise ValueError("通道数不匹配！")
    # 根据列表进行分割
    cursor = 0
    for num in channel_num_list:
        path_lst.append(layer[:, cursor:cursor + num, :, :])
        cursor += num
    return path_lst

def path_split_sfl(layer, batch_num_list):
    path_list = []
    # 不分成多分，client和es之间一对一卸载，根据ES算力和client算力之间的比例进行模型的切分
    # 先检查通道数是否匹配，即tunnel_num_list求和是否等于layer.shape[1]
    if sum(batch_num_list) != layer.shape[0]:
        raise ValueError("batch数不匹配！")
    path_list.append(layer[0:batch_num_list[0], :, :, :])
    path_list.append(layer[batch_num_list[0]:, :, :, :])

    return path_list

def path_split_for_cifar(layer):
    path_lst = []
    ly_b = layer[:, :, 0:44, 0:44]
    ly_c = layer[:, :, 0:44, 16:60]
    ly_d = layer[:, :, 16:60, 0:44]
    ly_e = layer[:, :, 16:60, 16:60]

    path_lst.append(ly_b)
    path_lst.append(ly_c)
    path_lst.append(ly_d)
    path_lst.append(ly_e)

    return path_lst

def path_split_for_fmnist(layer):
    path_lst = []
    ly_b = layer[:, :, 0:36, 0:36]
    ly_c = layer[:, :, 0:36, 24:60]
    ly_d = layer[:, :, 24:60, 0:36]
    ly_e = layer[:, :, 24:60, 24:60]

    path_lst.append(ly_b)
    path_lst.append(ly_c)
    path_lst.append(ly_d)
    path_lst.append(ly_e)

    return path_lst

def path_split_for_vgg(layer):
    path_lst = []
    ly_b = layer[:, :, 0:16, 0:16]
    ly_c = layer[:, :, 0:16, 16:32]
    ly_d = layer[:, :, 16:32, 0:16]
    ly_e = layer[:, :, 16:32, 16:32]

    path_lst.append(ly_b)
    path_lst.append(ly_c)
    path_lst.append(ly_d)
    path_lst.append(ly_e)

    return path_lst


def layer_fusion(output1, output2, output3, output4):
    """
    将四个client的输出进行融合
    :param output1: client1的输出
    :param output2: client2的输出
    :param output3: client3的输出
    :param output4: client4的输出
    :return: 融合后的输出
    """
    top = torch.cat((output1, output2), dim=3)
    bottom = torch.cat((output3, output4), dim=3)
    x_fused = torch.cat((top, bottom), dim=2)
    return x_fused


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# 计算余弦相似度
def cosine_similarity(tensor1, tensor2):
    return torch.nn.functional.cosine_similarity(tensor1.flatten(), tensor2.flatten(), dim=0)


# kahan求和算法
def kahan_sum(grads, device):
    # 初始化总和和补偿值，形状与第一个梯度张量相同
    better_sum = torch.zeros_like(grads[0]).to(device)
    c = torch.zeros_like(grads[0]).to(device)

    for grad in grads:
        # 逐元素应用 Kahan 求和算法
        y = grad - c
        t = better_sum + y
        c = (t - better_sum) - y
        better_sum = t

    return better_sum


# 加载日志，读取历史记录每个epoch的Loss和ACC
def load_log_data(log_file):
    epochs = []
    train_losses_fused = []
    train_accs_fused = []
    train_losses_non_fused = []
    train_accs_non_fused = []
    val_losses = []
    val_accs = []

    with open(log_file, 'r') as f:
        for line in f:
            epoch, mode, group, loss, acc = line.strip().split(',')
            epoch = int(epoch)
            loss = float(loss)
            acc = float(acc)

            if mode == 'train':
                if group == 'fused':
                    train_losses_fused.append(loss)
                    train_accs_fused.append(acc)
                elif group == 'non_fused':
                    train_losses_non_fused.append(loss)
                    train_accs_non_fused.append(acc)
            elif mode == 'validation':
                if group == 'fused':
                    val_losses.append(loss)
                    val_accs.append(acc)
                else:
                    continue

            if epoch not in epochs:
                epochs.append(epoch)

    return epochs, train_losses_fused, train_accs_fused, train_losses_non_fused, train_accs_non_fused, val_losses, val_accs


def plot_from_log(log_file, save_dir, file_name):
    epochs, train_losses_fused, train_accs_fused, train_losses_non_fused, train_accs_non_fused, val_losses, val_accs = load_log_data(
        log_file)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses_fused, label='Train Loss (Fused)')
    plt.plot(epochs, train_losses_non_fused, label='Train Loss (Non-Fused)', linestyle='--')
    plt.plot(epochs, val_losses, label='Validation Loss', linestyle='-.')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.xticks(epochs)  # 确保横坐标为整数epoch
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs_fused, label='Train Accuracy (Fused)')
    plt.plot(epochs, train_accs_non_fused, label='Train Accuracy (Non-Fused)', linestyle='--')
    plt.plot(epochs, val_accs, label='Validation Accuracy', linestyle='-.')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.xticks(epochs)  # 确保横坐标为整数epoch
    plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    plt.suptitle('Training and Validation Loss and Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, file_name))
    plt.close()


def round_to_n_decimal_places(tensor, n):
    factor = 10.0 ** n
    return torch.round(tensor * factor) / factor


def adaptive_round(tensor, precision):
    return torch.round(tensor / precision) * precision
    # return tensor.to(torch.int32).to(torch.float32)


def float_to_fixed(tensor, scale):
    return torch.round(tensor * scale).int()


def fixed_to_float(tensor, scale):
    return tensor.float() / scale


def truncate_tensor(tensor, bits_to_keep):
    """
    对输入的张量进行截断操作，保留指定数量的尾数位。

    参数:
    tensor (torch.Tensor): 输入的梯度张量。
    bits_to_keep (int): 要保留的有效位数。

    返回:
    torch.Tensor: 截断后的张量。
    """
    shift = 23 - bits_to_keep  # 23 是32位浮点数的尾数位数
    scale_factor = 2 ** shift
    truncated_tensor = torch.round(tensor * scale_factor) / scale_factor

    return truncated_tensor


def float_to_binary(num):
    """将浮点数转换为IEEE 754二进制表示"""
    [d] = struct.unpack(">I", struct.pack(">f", num))
    return f'{d:032b}'


def print_tensor_high_precision(tensor, precision=10, level=0):
    """
    高精度打印张量中的浮点数，支持多维张量。

    参数:
    tensor (torch.Tensor): 需要打印的张量。
    precision (int): 打印的精度，小数点后的位数。
    level (int): 当前递归层级，用于控制缩进。
    """
    indent = '  ' * level  # 缩进控制
    if tensor.dim() == 1:
        format_string = f"{{:.{precision}f}}"
        tensor_str = ', '.join([format_string.format(value.item()) for value in tensor])
        print(f"{indent}[{tensor_str}]")
    else:
        print(f"{indent}[")
        for sub_tensor in tensor:
            print_tensor_high_precision(sub_tensor, precision, level + 1)
        print(f"{indent}]")


def print_first_pixel_high_precision(tensor, precision=10):
    """
    高精度打印张量中的第一个浮点数。

    参数:
    tensor (torch.Tensor): 需要打印的张量。
    precision (int): 打印的精度，小数点后的位数。
    """
    format_string = f"{{:.{precision}f}}"

    # 获取张量中的第一个元素（无论维度是多少）
    first_value = tensor.flatten()[0].item()

    # 打印第一个元素
    print("十进制: ", format_string.format(first_value), "\nIEEE 754: ", float_to_binary(first_value))


def round_tensor_clear_bits_gpu(tensor, n):
    if tensor.dtype == torch.float32:
        # 对应 IEEE 754 单精度浮点数
        mantissa_bits = 23
        exp_bits = 8
        max_exp = (1 << exp_bits) - 1
        tensor_int = tensor.view(torch.int32)
    elif tensor.dtype == torch.float64:
        # 对应 IEEE 754 双精度浮点数
        mantissa_bits = 52
        exp_bits = 11
        max_exp = (1 << exp_bits) - 1
        tensor_int = tensor.view(torch.int64)
    else:
        raise ValueError("Tensor must be of type float32 or float64")

    # 掩码生成，保留高位，清零低位
    mantissa_mask = ((1 << mantissa_bits) - 1) ^ ((1 << n) - 1)
    exponent_mask = (max_exp << mantissa_bits)
    sign_mask = 0x80000000 if tensor.dtype == torch.float32 else 0x8000000000000000

    # 清除尾数的低N位
    rounded_tensor_int = tensor_int & (mantissa_mask | exponent_mask | sign_mask)

    # 将整数表示转换回浮点数
    rounded_tensor = rounded_tensor_int.view(tensor.dtype)

    return rounded_tensor


def find_nonzero_indices(tensor):
    """
    输入一个张量，返回其中所有不等于0.0元素的索引。

    参数:
    tensor (torch.Tensor): 输入的张量。

    返回:
    torch.Tensor: 非零元素的索引张量，每一行表示一个元素的多维索引。
    """
    # 使用torch.nonzero()函数获取所有非零元素的索引
    indices = torch.nonzero(tensor, as_tuple=False)
    return indices


def custom_round(tensor, N):
    # 将张量转换为int32表示
    int_representation = tensor.view(torch.int32)

    # 提取符号位、指数部分和尾数部分
    sign = int_representation.bitwise_and(0x80000000)
    exponent = int_representation.bitwise_and(0x7F800000)
    mantissa = int_representation.bitwise_and(0x007FFFFF)

    # 生成用于置零的掩码
    mask = (1 << N) - 1
    rounding_mask = 1 << (N - 1)

    # 判断是否需要进位
    rounding_bit = mantissa.bitwise_and(rounding_mask) << 1
    mantissa = mantissa & ~mask  # 将低N位置零

    # 如果第N位是1，进行进位
    mantissa += rounding_bit

    # 处理可能的进位溢出
    carry_over = mantissa.bitwise_and(~0x007FFFFF)
    mantissa = mantissa.bitwise_and(0x007FFFFF)
    exponent += (carry_over != 0).to(torch.int32) << 23  # 如果进位超出尾数范围，指数+1

    # 重组浮点数
    rounded_int = sign | exponent | mantissa
    rounded_tensor = rounded_int.view(torch.float32)

    return rounded_tensor


def client_send_model(model, src):
    for param in model.parameters():
        dist.broadcast(param.data, src=src)  # src=0 表示从 rank 0 发送


def helper_recv_model(model):
    for param in model.parameters():
        dist.broadcast(param.data, src=0)  # src=0 表示从 rank 0 发送
