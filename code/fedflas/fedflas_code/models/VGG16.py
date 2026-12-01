import torch
import torch.nn as nn


class VGG16(nn.Module):
    def __init__(self, num_classes=1000):
        super(VGG16, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        self.Block1_conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.Block1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.Block1_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block2_conv1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.Block2_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.Block2_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block3_conv1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.Block3_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.Block3_conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.Block3_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block4_conv1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.Block4_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block4_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block4_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block5_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # self.features = nn.Sequential(
        #     # Block 1
        #     nn.Conv2d(3, 64, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(64, 64, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #
        #     # Block 2
        #     nn.Conv2d(64, 128, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(128, 128, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #
        #     # Block 3
        #     nn.Conv2d(128, 256, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #
        #     # Block 4
        #     nn.Conv2d(256, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #
        #     # Block 5
        #     nn.Conv2d(512, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        # )
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.relu(self.Block1_conv1(x))
        x = self.relu(self.Block1_conv2(x))
        x = self.Block1_pool(x)

        x = self.relu(self.Block2_conv1(x))
        x = self.relu(self.Block2_conv2(x))
        x = self.Block2_pool(x)

        x = self.relu(self.Block3_conv1(x))
        x = self.relu(self.Block3_conv2(x))
        x = self.relu(self.Block3_conv3(x))
        x = self.Block3_pool(x)

        x = self.relu(self.Block4_conv1(x))
        x = self.relu(self.Block4_conv2(x))
        x = self.relu(self.Block4_conv3(x))
        x = self.Block4_pool(x)

        x = self.relu(self.Block5_conv1(x))
        x = self.relu(self.Block5_conv2(x))
        x = self.relu(self.Block5_conv3(x))
        x = self.Block5_pool(x)

        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class VGG16_split(nn.Module):
    def __init__(self, num_classes=1000):
        super(VGG16_split, self).__init__()
        self.relu = nn.ReLU(inplace=True)

        self.Block1_conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.Block1_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.Block1_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block2_conv1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.Block2_conv2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.Block2_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block3_conv1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.Block3_conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.Block3_conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.Block3_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block4_conv1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.Block4_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block4_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block4_pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Block5_conv1 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_conv3 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.Block5_pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.relu(self.Block1_conv1(x))
        x = self.relu(self.Block1_conv2(x))
        x = self.Block1_pool(x)

        x = self.relu(self.Block2_conv1(x))
        x = self.relu(self.Block2_conv2(x))
        x = self.Block2_pool(x)

        x = self.relu(self.Block3_conv1(x))
        x = self.relu(self.Block3_conv2(x))
        x = self.relu(self.Block3_conv3(x))
        x = self.Block3_pool(x)

        x = self.relu(self.Block4_conv1(x))
        x = self.relu(self.Block4_conv2(x))
        x = self.relu(self.Block4_conv3(x))
        x = self.Block4_pool(x)

        x = self.relu(self.Block5_conv1(x))
        x = self.relu(self.Block5_conv2(x))
        x = self.relu(self.Block5_conv3(x))
        x = self.Block5_pool(x)

        return x


class VGG16_combine(nn.Module):
    def __init__(self, num_classes=1000):
        super(VGG16_combine, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
