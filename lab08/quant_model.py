"""Quantizable variant of BaselineCNN for eager-mode static quantization:
adds QuantStub/DeQuantStub, and gives each ReLU its own module instance
(static quantization's observers are forward hooks keyed by module
instance -- reusing one nn.ReLU for three call sites would blend three
different activation distributions into a single observer)."""

import torch
import torch.nn as nn
from torch.quantization import DeQuantStub, QuantStub


class QuantizableBaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.relu3 = nn.ReLU()
        self.relu4 = nn.ReLU()
        self.fc1 = nn.Linear(128 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.pool(x)
        x = self.relu3(self.conv3(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.relu4(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)

    def load_from_baseline_state_dict(self, state_dict):
        own_state = self.state_dict()
        for k in ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias",
                   "conv3.weight", "conv3.bias", "fc1.weight", "fc1.bias",
                   "fc2.weight", "fc2.bias"]:
            own_state[k] = state_dict[k]
        self.load_state_dict(own_state)
