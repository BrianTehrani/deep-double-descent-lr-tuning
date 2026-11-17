"""Datasets with symmetric label noise, following Nakkiran et al. (2019), Section 4.

Label noise with probability p: a sample keeps its correct label with probability 1 - p,
otherwise it gets a uniformly random *incorrect* label. Noise is sampled once (not per epoch).

The subset, the train/validation split and the noisy labels depend only on `data_seed`,
so every learning-rate arm that shares a seed sees exactly the same data (paired design).
Validation labels are noisy too: they come from the same noisy pool as training, so choosing
a learning rate on them never uses clean labels. Test labels are clean.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Split:
    x: torch.Tensor        # float32 inputs, (N, C, H, W) or (N, D)
    y: torch.Tensor        # int64 labels used for training/evaluation (noisy for train/val)
    y_clean: torch.Tensor  # int64 true labels
    noisy: torch.Tensor    # bool, True where y != y_clean

    def to(self, device) -> "Split":
        return Split(self.x.to(device), self.y.to(device), self.y_clean.to(device), self.noisy.to(device))

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class Data:
    train: Split
    val: Split
    test: Split
    num_classes: int
    input_shape: tuple

    def to(self, device) -> "Data":
        return Data(self.train.to(device), self.val.to(device), self.test.to(device),
                    self.num_classes, self.input_shape)


def add_label_noise(y: np.ndarray, p: float, num_classes: int, rng: np.random.Generator):
    """Return (noisy_labels, flipped_mask). Flipped labels are uniform over the K - 1 wrong classes."""
    y = np.asarray(y, dtype=np.int64)
    flip = rng.random(len(y)) < p
    offsets = rng.integers(1, num_classes, size=len(y))  # 1..K-1, so never the true class
    y_noisy = np.where(flip, (y + offsets) % num_classes, y)
    return y_noisy, flip


def _synthetic(n_pool: int = 20000, n_test: int = 5000, dim: int = 50, num_classes: int = 10):
    """Gaussian mixture with fixed class means (seed 0). No download; used for tests and smoke runs."""
    rng = np.random.default_rng(0)
    means = rng.normal(0, 1.0, size=(num_classes, dim))

    def sample(n):
        y = rng.integers(0, num_classes, size=n)
        x = means[y] + rng.normal(0, 1.5, size=(n, dim))
        return x.astype(np.float32), y

    x_pool, y_pool = sample(n_pool)
    x_test, y_test = sample(n_test)
    return x_pool, y_pool, x_test, y_test, num_classes


def _torchvision(name: str, root: str):
    from torchvision import datasets  # imported lazily so tests do not need torchvision

    cls = {"mnist": datasets.MNIST, "cifar10": datasets.CIFAR10}[name]
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    if name == "mnist":
        x_pool = tr.data.numpy()[:, None].astype(np.float32) / 255.0     # (N, 1, 28, 28)
        x_test = te.data.numpy()[:, None].astype(np.float32) / 255.0
    else:
        x_pool = tr.data.transpose(0, 3, 1, 2).astype(np.float32) / 255.0  # (N, 3, 32, 32)
        x_test = te.data.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return x_pool, np.asarray(tr.targets), x_test, np.asarray(te.targets), 10


def load(name: str, n_train: int, n_val: int, noise: float, data_seed: int, root: str | None = None) -> Data:
    """Load `name` ("synthetic", "mnist", "cifar10"), subsample, split, add label noise, standardize.

    n_train = 0 means "use everything not taken by validation".
    """
    root = root or os.environ.get("DD_DATA", "data")
    if name == "synthetic":
        x_pool, y_pool, x_test, y_test, k = _synthetic()
    elif name in ("mnist", "cifar10"):
        x_pool, y_pool, x_test, y_test, k = _torchvision(name, root)
    else:
        raise ValueError(f"unknown dataset {name!r}")

    rng = np.random.default_rng(data_seed)
    if n_train <= 0:
        n_train = len(y_pool) - n_val
    if n_train + n_val > len(y_pool):
        raise ValueError(f"n_train + n_val = {n_train + n_val} exceeds pool size {len(y_pool)}")
    idx = rng.permutation(len(y_pool))[: n_train + n_val]
    y_sub_clean = y_pool[idx]
    y_sub_noisy, flip = add_label_noise(y_sub_clean, noise, k, rng)

    x_sub = x_pool[idx]
    # Standardize with statistics of the training part only (per channel for images).
    axes = (0,) if x_sub.ndim == 2 else (0, 2, 3)
    mean = x_sub[:n_train].mean(axis=axes, keepdims=True)
    std = x_sub[:n_train].std(axis=axes, keepdims=True) + 1e-8
    x_sub = (x_sub - mean) / std
    x_test = (x_test - mean) / std

    def split(x, y, yc, fl):
        return Split(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y).long(),
                     torch.from_numpy(np.asarray(yc)).long(), torch.from_numpy(fl))

    tr = split(x_sub[:n_train], y_sub_noisy[:n_train], y_sub_clean[:n_train], flip[:n_train])
    va = split(x_sub[n_train:], y_sub_noisy[n_train:], y_sub_clean[n_train:], flip[n_train:])
    te = split(x_test, np.asarray(y_test), y_test, np.zeros(len(y_test), dtype=bool))
    return Data(tr, va, te, k, tuple(x_sub.shape[1:]))
