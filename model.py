"""Editable AutoResearch surface for EEG motor imagery classification.

The autonomous agent may modify this file only.

Required interface:
- build_model(n_channels, n_classes, sfreq, input_samples) -> torch.nn.Module
- make_training_config() -> dict
- preprocess_epochs(X_train, y_train, X_val, y_val, X_test, y_test, sfreq) -> tuple

Arrays are expected as float32 with shape:
    (n_trials, n_channels, n_samples)
Labels are integer class indices in [0, n_classes-1].
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class EEGNetTiny(nn.Module):
    """Small EEGNet-style baseline.

    This is intentionally simple. AutoResearch should improve it while preserving
    the public interface and latency/training guardrails.
    """

    def __init__(self, n_channels: int, n_classes: int, input_samples: int):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(8),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=(n_channels, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(0.25),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=(1, 16), padding=(0, 8), groups=16, bias=False),
            nn.Conv2d(16, 16, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(0.25),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, input_samples)
            flat = self.separable(self.spatial(self.temporal(dummy))).flatten(1).shape[1]
        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, samples)
        x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        x = x.flatten(1)
        return self.classifier(x)


def build_model(n_channels: int, n_classes: int, sfreq: float, input_samples: int) -> nn.Module:
    return EEGNetTiny(n_channels=n_channels, n_classes=n_classes, input_samples=input_samples)


def make_training_config() -> dict:
    return {
        "epochs": 80,
        "batch_size": 32,
        "lr": 1e-3,
        "weight_decay": 1e-3,
        "patience": 15,
        "label_smoothing": 0.0,
    }


def _standardize(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    # Per-channel z-score using training data only.
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True) + 1e-6
    return tuple(((x - mean) / std).astype("float32") for x in (train, *others))


def preprocess_epochs(X_train, y_train, X_val, y_val, X_test, y_test, sfreq):
    """Preprocess arrays without leakage.

    This baseline only standardizes using training statistics. AutoResearch may
    add filtering/augmentation here if it uses training data only and preserves
    labels/splits.
    """
    X_train, X_val, X_test = _standardize(X_train, X_val, X_test)
    return X_train, y_train, X_val, y_val, X_test, y_test
