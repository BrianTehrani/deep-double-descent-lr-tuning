"""Width-parameterized models.

- mlp:      one hidden layer of `width` ReLU units (toy experiments).
- cnn5:     Nakkiran et al.'s 5-layer CNN, conv widths [k, 2k, 4k, 8k] + linear layer.
- resnet18: pre-activation ResNet18 with stage widths [k, 2k, 4k, 8k]; k = 64 is standard ResNet18.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, width: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, num_classes))

    def forward(self, x):
        return self.net(x)


def _conv_bn_relu(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]


class CNN5(nn.Module):
    def __init__(self, in_ch: int, k: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_bn_relu(in_ch, k),
            *_conv_bn_relu(k, 2 * k), nn.MaxPool2d(2),
            *_conv_bn_relu(2 * k, 4 * k), nn.MaxPool2d(2),
            *_conv_bn_relu(4 * k, 8 * k), nn.MaxPool2d(2),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
        )
        self.fc = nn.Linear(8 * k, num_classes)

    def forward(self, x):
        return self.fc(self.features(x))


class PreActBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Conv2d(c_in, c_out, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        sc = self.shortcut(out) if self.shortcut is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + sc


class PreActResNet18(nn.Module):
    def __init__(self, in_ch: int, k: int, num_classes: int):
        super().__init__()
        widths = [k, 2 * k, 4 * k, 8 * k]
        self.conv1 = nn.Conv2d(in_ch, k, 3, 1, 1, bias=False)
        layers, c = [], k
        for i, w in enumerate(widths):
            for j in range(2):
                layers.append(PreActBlock(c, w, 2 if (j == 0 and i > 0) else 1))
                c = w
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        out = self.layers(self.conv1(x))
        out = F.adaptive_avg_pool2d(F.relu(self.bn(out)), 1).flatten(1)
        return self.fc(out)


def build(name: str, width: int, num_classes: int, input_shape: tuple) -> nn.Module:
    if name == "mlp":
        return MLP(math.prod(input_shape), width, num_classes)
    if len(input_shape) != 3:
        raise ValueError(f"{name} needs image inputs (C, H, W), got shape {input_shape}")
    if name == "cnn5":
        return CNN5(input_shape[0], width, num_classes)
    if name == "resnet18":
        return PreActResNet18(input_shape[0], width, num_classes)
    raise ValueError(f"unknown model {name!r}")


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
