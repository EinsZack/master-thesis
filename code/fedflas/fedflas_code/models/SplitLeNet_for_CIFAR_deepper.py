import torch
import torch.nn as nn


# 测试用模型，也可以正常跑MINST数据集
class SplitLeNet_split(nn.Module):
    def __init__(self):
        super(SplitLeNet_split, self).__init__()
        self.conv11 = nn.Conv2d(3, 3, kernel_size=5, padding=2)
        self.convup1 = nn.Conv2d(3, 16, kernel_size=1)
        self.Bn1 = nn.BatchNorm2d(16)
        self.convdown1 = nn.Conv2d(16, 3, kernel_size=1)
        self.conv12 = nn.Conv2d(3, 3, kernel_size=5, padding=2)
        self.conv13 = nn.Conv2d(3, 3, kernel_size=5, padding=2)
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.pool1 = nn.MaxPool2d(2)
        self.conv21 = nn.Conv2d(6, 6, kernel_size=5, padding=2)
        self.convup2 = nn.Conv2d(6, 32, kernel_size=1)
        self.Bn2 = nn.BatchNorm2d(32)
        self.convdown2 = nn.Conv2d(32, 6, kernel_size=1)
        self.conv22 = nn.Conv2d(6, 6, kernel_size=5, padding=2)
        self.conv23 = nn.Conv2d(6, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.conv11(x)
        x = self.convup1(x)
        x = self.Bn1(x)
        x = self.relu(x)
        x = self.convdown1(x)
        x = self.conv12(x)
        x = self.conv13(x)
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.relu(x)
        x = self.conv21(x)
        x = self.convup2(x)
        x = self.Bn2(x)
        x = self.relu(x)
        x = self.convdown2(x)
        x = self.conv22(x)
        x = self.conv23(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.relu(x)
        return x


class SplitLeNet_combine(nn.Module):
    def __init__(self):
        super(SplitLeNet_combine, self).__init__()
        # 根据计算，到全连接层应当是5*5*16=400
        self.linear1 = nn.Linear(400, 128)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, 10)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = x.view(x.size(0), -1)  # 展平
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.linear3(x)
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
