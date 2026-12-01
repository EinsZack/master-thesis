import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as data
import os

def channel_shuffle(x, groups):
    B, C, H, W = x.size()
    x = x.reshape(B, groups, C // groups, H, W)
    x = x.transpose(1, 2).contiguous()
    return x.reshape(B, C, H, W)


class ShuffleUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(ShuffleUnit, self).__init__()
        self.stride = stride
        mid_channels = out_channels // 2

        if stride == 1:
            self.branch2 = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=0, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=0, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )

            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=0, groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.Conv2d(mid_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        out = channel_shuffle(out, 2)
        return out


class ShuffleNet_split_no_pad(nn.Module):
    def __init__(self, out_stage=3):
        super(ShuffleNet_split_no_pad, self).__init__()
        self.out_stage = out_stage

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=0, bias=False),  # 32 -> 30
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True)
        )

        self.stage2 = nn.Sequential(  # 30 -> 14
            ShuffleUnit(24, 48, stride=2),  # 30 -> 28 -> 13
            ShuffleUnit(48, 48, stride=1)   # 13 -> 11
        )
        self.stage3 = nn.Sequential(  # 11 -> 4
            ShuffleUnit(48, 96, stride=2),  # 11 -> 9 -> 4
            ShuffleUnit(96, 96, stride=1)   # 4 -> 2
        )
        self.stage4 = nn.Sequential(  # 2 -> -
            ShuffleUnit(96, 192, stride=2),  # 2 -> 0 (invalid), skip if not needed
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.stage2(x)
        if self.out_stage == 2:
            return x
        x = self.stage3(x)
        if self.out_stage == 3:
            return x
        x = self.stage4(x)
        return x


class ShuffleNet_combine_no_pad(nn.Module):
    def __init__(self, in_channels=96, num_classes=100):
        super(ShuffleNet_combine_no_pad, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class ShuffleNetV2_SFL_no_pad(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.split = ShuffleNet_split_no_pad(out_stage=3)
        self.combine = ShuffleNet_combine_no_pad(in_channels=96, num_classes=num_classes)

    def forward(self, x, y):  # y = [split, combine]
        if y[0]:
            x = self.split(x)
        if y[1]:
            x = self.combine(x)
        return x

# 训练器类
class CIFAR100Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ShuffleNetV2_SFL_no_pad(num_classes=100).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.1)

        # 数据加载，96x96输入
        transform_train = transforms.Compose([
            transforms.Resize((226, 226)),
            # transforms.RandomCrop(96, padding=4),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
        ])
        transform_test = transforms.Compose([
            transforms.Resize((226, 226)),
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
            midputs = self.model(images, y=[1, 0])
            outputs = self.model(midputs, y=[0, 1])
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
        print(f'Epoch {epoch+1}/{self.args.epochs}, Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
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
