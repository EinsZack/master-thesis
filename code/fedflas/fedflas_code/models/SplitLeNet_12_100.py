import torch
import torch.nn as nn


# 测试用模型，也可以正常跑MINST数据集
class SplitLeNet_split(nn.Module):
    def __init__(self):
        super(SplitLeNet_split, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3)
        self.pool1 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3)
        self.pool2 = nn.MaxPool2d(2)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3)
        self.pool3 = nn.MaxPool2d(2)
        self.relu = nn.ReLU()

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.pool2(x)
        x = self.relu(x)
        x = self.conv5(x)
        x = self.conv6(x)
        x = self.pool3(x)
        x = self.relu(x)
        return x

class SplitLeNet_combine(nn.Module):
    def __init__(self):
        super(SplitLeNet_combine, self).__init__()
        # self.linear1 = nn.Linear(12*12*256, 512)
        self.linear1 = nn.Linear(4*4*256, 512)  # 如果是GAS，启用这个
        self.linear2 = nn.Linear(512, 256)
        self.linear3 = nn.Linear(256, 100)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = x.view(x.size(0), -1)  # 展平
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.linear3(x)
        return x

class SplitLeNet12(nn.Module):
    def __init__(self):
        super(SplitLeNet12, self).__init__()
        self.split = SplitLeNet_split()
        self.combine = SplitLeNet_combine()

    def forward(self, x, y):
        if y[0] == 1:
            x = self.split(x)
        if y[1] == 1:
            x = self.combine(x)
        return x

# import torch
# import torch.nn as nn
#
#
# # 测试用模型，也可以正常跑MINST数据集
# class SplitLeNet_split(nn.Module):
#     def __init__(self):
#         super(SplitLeNet_split, self).__init__()
#         self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
#         self.conv2 = nn.Conv2d(32, 32, kernel_size=3)
#         self.pool1 = nn.MaxPool2d(2)
#         self.conv3 = nn.Conv2d(32, 64, kernel_size=3)
#         self.conv4 = nn.Conv2d(64, 64, kernel_size=3)
#         self.pool2 = nn.MaxPool2d(2)
#         self.conv5 = nn.Conv2d(64, 128, kernel_size=3)
#         self.conv6 = nn.Conv2d(128, 128, kernel_size=3)
#         self.pool3 = nn.MaxPool2d(2)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):  # y是控制变量，控制模型的两个阶段
#         x = self.conv1(x)
#         x = self.conv2(x)
#         x = self.pool1(x)
#         x = self.relu(x)
#         x = self.conv3(x)
#         x = self.conv4(x)
#         x = self.pool2(x)
#         x = self.relu(x)
#         x = self.conv5(x)
#         x = self.conv6(x)
#         x = self.pool3(x)
#         x = self.relu(x)
#         return x
#
# class SplitLeNet_combine(nn.Module):
#     def __init__(self):
#         super(SplitLeNet_combine, self).__init__()
#         self.linear1 = nn.Linear(12*12*128, 382)
#         # self.linear1 = nn.Linear(12*12*128, 382)
#         self.linear2 = nn.Linear(382, 192)
#         self.linear3 = nn.Linear(192, 100)
#
#     def forward(self, x):  # y是控制变量，控制模型的两个阶段
#         x = x.view(x.size(0), -1)  # 展平
#         x = self.linear1(x)
#         x = self.linear2(x)
#         x = self.linear3(x)
#         return x
#
# class SplitLeNet12(nn.Module):
#     def __init__(self):
#         super(SplitLeNet12, self).__init__()
#         self.split = SplitLeNet_split()
#         self.combine = SplitLeNet_combine()
#
#     def forward(self, x, y):
#         if y[0] == 1:
#             x = self.split(x)
#         if y[1] == 1:
#             x = self.combine(x)
#         return x