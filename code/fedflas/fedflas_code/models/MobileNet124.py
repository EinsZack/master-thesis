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

    def forward(self, x):
        # x = self.conv1(x)
        x = self.features(x)
        return x


class MobileNet_combine(nn.Module):
    def __init__(self, in_channels=1024, num_classes=100):
        super(MobileNet_combine, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_channels, num_classes)
        )

    def forward(self, x):
        x = self.avgpool(x)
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


# 训练器类
class CIFAR100Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MobileNet(alpha=1.0, num_classes=100).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.1)

        # 数据加载，96x96输入
        transform_train = transforms.Compose([
            transforms.Resize((298, 298)),
            # transforms.RandomCrop(96, padding=4),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])
        transform_test = transforms.Compose([
            transforms.Resize((298, 298)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])

        self.train_data = torchvision.datasets.CIFAR100(
            root=args.dataset_dir,
            train=True,
            transform=transform_train,
            download=True
        )
        self.train_loader = data.DataLoader(
            self.train_data,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=True
        )

        self.test_data = torchvision.datasets.CIFAR100(
            root=args.dataset_dir,
            train=False,
            transform=transform_test,
            download=True
        )
        self.test_loader = data.DataLoader(
            self.test_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False
        )

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            midputs = self.model(images, y=[1, 0, 0])
            midmidputs = self.model(midputs, y=[0, 1, 0])
            outputs = self.model(midmidputs, y=[0, 0, 1])
            # outputs = self.model(images, y=[1, 1])
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        self.scheduler.step()
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct / total
        print(f'Epoch {epoch + 1}/{self.args.epochs}, Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
        return epoch_loss, epoch_acc

    def evaluate(self):
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images, y=[1, 1])
                loss = self.criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        test_loss = running_loss / len(self.test_loader)
        test_acc = 100 * correct / total
        print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        return test_loss, test_acc

    def train(self):
        best_acc = 0.0
        for epoch in range(self.args.epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            test_loss, test_acc = self.evaluate()

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(self.model.state_dict(), os.path.join(self.args.dataset_dir, 'best_model.pth'))
                print(f'Saved best model with Test Acc: {best_acc:.2f}%')


# 示例使用
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, default='../data', help='Dataset directory')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    args = parser.parse_args()

    trainer = CIFAR100Trainer(args)
    trainer.train()
