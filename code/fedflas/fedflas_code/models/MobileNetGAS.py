import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as data
import os


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=0,
            groups=in_channels,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


class MobileNet_local(nn.Module):
    def __init__(self, out_channels, stride):
        super(MobileNet_local, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class MobileNet_split(nn.Module):
    def __init__(self, alpha=1.0, input_channels=16):
        super(MobileNet_split, self).__init__()
        cfg = [
            (64, 1),
            (64, 2),
            (128, 1),
            (128, 2),
            (256, 1),
            (256, 2),
            (512, 1),
            (1024, 1),
        ]
        layers = []
        in_channels = int(input_channels * alpha)
        for out_channels, stride in cfg:
            out_channels = int(out_channels * alpha)
            layers.append(DepthwiseSeparableConv(in_channels, out_channels, stride))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        # x = self.conv1(x)
        x = self.features(x)
        x = self.avgpool(x)
        return x


class MobileNet_combine(nn.Module):
    def __init__(self, in_channels=1024, num_classes=100):
        super(MobileNet_combine, self).__init__()
        # self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_channels, num_classes)
        )

    def forward(self, x):
        # x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class MobileNet(nn.Module):
    def __init__(self, alpha=0.5, num_classes=100):
        super(MobileNet, self).__init__()
        self.local = MobileNet_local(out_channels=16, stride=1)
        self.split = MobileNet_split(alpha=alpha, input_channels=16)
        self.combine = MobileNet_combine(in_channels=int(1024 * alpha), num_classes=num_classes)

    def forward(self, x, y):
        if y[0] == 1:
            x = self.local(x)
        if y[1] == 1:
            x = self.split(x)
        if y[2] == 1:
            x = self.combine(x)
        return x

