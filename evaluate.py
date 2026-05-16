"""Immutable evaluation utilities for EEG motor imagery AutoResearch.

The autonomous agent must not edit this file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    kappa: float
    latency_ms: float


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, latency_ms: float) -> Metrics:
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        kappa=float(cohen_kappa_score(y_true, y_pred)),
        latency_ms=float(latency_ms),
    )


def measure_latency_ms(model: torch.nn.Module, sample: torch.Tensor, repeats: int = 100) -> float:
    model.eval()
    sample = sample[:1]
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample)
        start = time.perf_counter()
        for _ in range(repeats):
            _ = model(sample)
        end = time.perf_counter()
    return (end - start) * 1000.0 / repeats


def assert_guardrails(metrics: Metrics, train_seconds: float) -> None:
    if metrics.latency_ms >= 100.0:
        raise RuntimeError(f"Latency guardrail failed: {metrics.latency_ms:.3f} ms >= 100 ms")
    if train_seconds > 600.0:
        raise RuntimeError(f"Calibration budget failed: {train_seconds:.3f} s > 600 s")
