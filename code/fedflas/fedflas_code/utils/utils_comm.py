# ================================================================
# 这部分是通信模块的工具函数，因为功能和其它的神经网络用的函数不一样，所以单独写了一个文件
# ================================================================
import numpy as np
import os
import torch.distributed as dist
import torch
import torch.nn as nn

from utils.utils import kahan_sum


def client_send_tensor(tensor, dst):
    # 单独写出来为了后续可拓展
    dist.send(tensor, dst)
    print("Client send tensor to server")
    return


def client_recv_tensor(tensor, src):
    # 单独写出来为了后续可拓展
    dist.recv(tensor, src)
    print("Client receive tensor from server")
    return


def client_send_model(model, dst):
    # 单独写出来为了后续可拓展
    print("Client send model to server")
    for param in model.parameters():
        dist.send(param.data, dst)
    return


def helper_recv_model(model, src):
    # 单独写出来为了后续可拓展
    print("Helper receive model from server")
    for param in model.parameters():
        dist.recv(param.data, src)
    print('Receive successfully')
    return


def helper_send_grad(model, dst):
    # 单独写出来为了后续可拓展
    print("Helper send grad to server")
    for param in model.parameters():
        dist.send(param.grad, dst)
    return


def client_recv_grad_and_fuse(model, src):
    # 单独写出来为了后续可拓展
    print("Client receive grad from server")
    for param in model.parameters():
        param_helper = torch.zeros_like(param)
        dist.recv(param_helper, src)
        param.grad = kahan_sum(param.grad, param_helper)

    return


def set_env_client(ip, wangkou, world_size, model):
    # 指定网口，ubuntu上必须要进行这部
    os.environ['GLOO_SOCKET_IFNAME'] = wangkou
    dist.init_process_group(backend='gloo', init_method='tcp://' + ip, rank=0, world_size=2)
    # TODO: 进行split层大小的协商，以及反向传播时的梯度大小，这些和模型的卷积核大小相关

    # 将参数发送到helper上
    # TODO:后期改成广播，先使用send实现
    client_send_model(model, 1)

    # 初始化结束
    return

def set_env_helper(ip, wangkou, world_size, model):
    # 指定网口，ubuntu上必须要进行这部
    os.environ['GLOO_SOCKET_IFNAME'] = wangkou
    dist.init_process_group(backend='gloo', init_method='tcp://' + ip, rank=1, world_size=2)
    # 接收参数
    helper_recv_model(model, 0)
    return