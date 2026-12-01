import torch
import torch.nn as nn


# 动态调整GroupNorm组数，避免通道数无法整除
def get_valid_num_groups(num_channels, max_groups=32):
    for g in reversed(range(1, max_groups + 1)):
        if num_channels % g == 0:
            return g
    return 1  # Fallback为InstanceNorm

# 基础模块
class InvertedResidual_PatchSafe(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, max_groups=32):
        super(InvertedResidual_PatchSafe, self).__init__()
        hidden_dim = in_channels * expand_ratio
        # 瓶颈结构，先升维后降维
        layers = []
        if expand_ratio != 1:  # 1*1，不改变尺寸
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.GroupNorm(get_valid_num_groups(hidden_dim, max_groups), hidden_dim))
            layers.append(nn.ReLU6(inplace=True))

        # 3x3 Depthwise卷积仅在尺寸充足时使用，确保不报错
        if stride == 2 or hidden_dim >= 16:
            layers.extend([  # stride=2时，-1 /2
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=0, groups=hidden_dim, bias=False),
                nn.GroupNorm(get_valid_num_groups(hidden_dim, max_groups), hidden_dim),
                nn.ReLU6(inplace=True),
            ])

        layers.extend([  # 恢复通道至out_channels
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(get_valid_num_groups(out_channels, max_groups), out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        # 删去了残差连接，保持轻量
        return self.conv(x)

class SplitMobileNet_local(nn.Module):
    def __init__(self, input_channel, max_groups=32):
        super(SplitMobileNet_local, self).__init__()
        features = []
        # 起始卷积，用于特征提取，这个可以大幅度缩减后续运算的计算量
        features.append(nn.Conv2d(3, input_channel, kernel_size=3, stride=2, padding=0, bias=False))  # 3-32
        features.append(nn.GroupNorm(get_valid_num_groups(input_channel, max_groups), input_channel))
        features.append(nn.ReLU6(inplace=True))

        self.Conv = nn.Sequential(*features)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.Conv(x)
        return x

class SplitMobileNet_parallel(nn.Module):
    def __init__(self, input_channel, last_channel=512, max_groups=32, width_mult=1.0):
        super(SplitMobileNet_parallel, self).__init__()
        block = InvertedResidual_PatchSafe
        features = []
        # 结构配置：(expand_ratio, out_channels, num_blocks, stride)
        setting = [
            [1, 64, 1, 1],   # 保守，避免快速尺寸缩小
            [6, 128, 1, 2],
            [6, 256, 1, 2],
            [6, 256, 1, 1],
            [6, 256, 1, 1],
        ]
        # 起始卷积，用于特征提取，这个可以大幅度缩减后续运算的计算量
        features.append(nn.Conv2d(3, input_channel, kernel_size=3, stride=2, padding=0, bias=False))  # 3-32
        features.append(nn.GroupNorm(get_valid_num_groups(input_channel, max_groups), input_channel))
        features.append(nn.ReLU6(inplace=True))
        # 模型主干，由多个InvertedResidual模块组成
        for t, c, n, s in setting:
            output_channel = int(c * width_mult)
            for _ in range(n):
                features.append(block(input_channel, output_channel, stride=s, expand_ratio=t, max_groups=max_groups))
                input_channel = output_channel
        # 最后的卷积层，输出特征图
        features.append(nn.Conv2d(input_channel, last_channel, kernel_size=1, bias=False))
        features.append(nn.GroupNorm(get_valid_num_groups(last_channel, max_groups), last_channel))
        features.append(nn.ReLU6(inplace=True))

        self.features = nn.Sequential(*features)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.features(x)
        return x

class SplitMobileNet_combine(nn.Module):
    def __init__(self, num_classes, last_channel):
        super(SplitMobileNet_combine, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(last_channel, num_classes)

    def forward(self, x):  # y是控制变量，控制模型的两个阶段
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x

class SplitMobileNet(nn.Module):
    def __init__(self, num_classes=100, width_mult=1.0, max_groups=32):
        super(SplitMobileNet, self).__init__()
        input_channel = int(32 * width_mult)
        last_channel = int(512 * width_mult)  # 控制最后通道数，保持轻量
        # self.local = SplitMobileNet_local(input_channel, max_groups)
        self.split = SplitMobileNet_parallel(input_channel, last_channel, max_groups, width_mult)
        self.combine = SplitMobileNet_combine(num_classes, last_channel)

    def forward(self, x, y):
        # if y[0] == 1:
        #     x = self.local(x)
        if y[0] == 1:
            x = self.split(x)
        if y[1] == 1:
            x = self.combine(x)
        return x