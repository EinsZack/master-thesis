import math

import torch
import torch.nn as nn


# 测试用模型，也可以正常跑MINST数据集
class SplitLeNet_split(nn.Module):
    def __init__(self):
        super(SplitLeNet_split, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        # self.conv1 = nn.Conv2d(1, 5, kernel_size=5, stride=2)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.pool2 = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.relu(x)
        return x

class SplitLeNet_combine(nn.Module):
    def __init__(self):
        super(SplitLeNet_combine, self).__init__()
        self.linear1 = nn.Linear(12*12*64, 10)
        # self.linear2 = nn.Linear(120, 84)
        # self.linear3 = nn.Linear(84, 10)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = x.view(x.size(0), -1)  # 展平
        x = self.linear1(x)
        # x = self.linear2(x)
        # x = self.linear3(x)
        return x

class SplitLeNet(nn.Module):
    def __init__(self):
        super(SplitLeNet, self).__init__()
        self.split = SplitLeNet_split()
        self.combine = SplitLeNet_combine()

    def forward(self, x, y):
        if y[0] == 1:
            x = self.split(x)
        if y[1] == 1:
            x = self.combine(x)
        return x