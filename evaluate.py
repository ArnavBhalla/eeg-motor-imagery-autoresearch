"""Immutable evaluation utilities for EEG motor imagery AutoResearch.

After the benchmark harness is accepted, this file is frozen: AutoResearch
agents may edit only ``model.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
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


# ---------------------------------------------------------------------------
# IMMUTABLE EVALUATOR CODE: prediction, metric, and latency measurement.
# Do not change this section during AutoResearch.
# ---------------------------------------------------------------------------


def predict_classes(model: torch.nn.Module, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    dataset = TensorDataset(torch.from_numpy(X.astype("float32", copy=False)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for (batch,) in loader:
            logits = model(batch.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64, copy=False)


def measure_latency_ms(model: torch.nn.Module, sample: torch.Tensor, repeats: int = 100) -> float:
    model.eval()
    device = next(model.parameters()).device
    sample = sample[:1]
    sample = sample.to(device)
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
