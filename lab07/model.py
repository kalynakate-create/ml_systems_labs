"""CNN architectures shared across labs 6-8: an oversized ~1M-parameter
baseline (also used as the "Lab 3 best model" stand-in in Lab 6, since Lab 3
isn't part of this repo) and a ~100k-parameter student for distillation."""

import torch.nn as nn


class BaselineCNN(nn.Module):
    """~0.9M parameters, Fashion-MNIST (1x28x28 -> 10 classes)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(128 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.relu(self.conv3(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class StudentCNN(nn.Module):
    """~0.1M parameters, same input/output shape as BaselineCNN."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    b, s = BaselineCNN(), StudentCNN()
    print(f"BaselineCNN: {count_params(b):,} parameters")
    print(f"StudentCNN : {count_params(s):,} parameters")
