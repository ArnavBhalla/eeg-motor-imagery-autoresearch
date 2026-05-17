"""Immutable experiment runner for EEG motor imagery AutoResearch.

After the benchmark harness is accepted, this file is frozen: AutoResearch
agents may edit only ``model.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import model as candidate_model
from evaluate import assert_guardrails, classification_metrics, measure_latency_ms, predict_classes
from prepare import (
    BCI2A_CLASSES,
    BCI2A_DIR,
    BCI2A_N_EEG_CHANNELS,
    BCI2A_SUBJECTS,
    bci2a_missing_files,
    ensure_layout,
    load_bci2a_subject,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["bci2a"], default="bci2a")
    parser.add_argument("--subject", type=int, default=1, choices=BCI2A_SUBJECTS)
    parser.add_argument("--budget-minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20240517)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# IMMUTABLE EVALUATOR CODE: training loop and benchmark orchestration.
# Do not change this file during AutoResearch. The only editable research
# surface is model.py, through build_model/make_training_config/preprocess_epochs.
# ---------------------------------------------------------------------------


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _as_float(value: object, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: object, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _training_config(smoke: bool) -> dict:
    cfg = candidate_model.make_training_config()
    if not isinstance(cfg, Mapping):
        raise TypeError("model.make_training_config() must return a dict-like object")
    cfg = dict(cfg)
    if smoke:
        cfg["epochs"] = min(_as_int(cfg.get("epochs"), 1), 1)
        cfg["patience"] = 1
    return cfg


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X.astype("float32", copy=False)),
        torch.from_numpy(y.astype("int64", copy=False)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: Mapping[str, object],
    budget_seconds: float,
    seed: int,
) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    epochs = max(1, _as_int(cfg.get("epochs"), 80))
    batch_size = max(1, _as_int(cfg.get("batch_size"), 32))
    lr = _as_float(cfg.get("lr"), 1e-3)
    weight_decay = _as_float(cfg.get("weight_decay"), 0.0)
    patience = max(1, _as_int(cfg.get("patience"), 15))
    label_smoothing = _as_float(cfg.get("label_smoothing"), 0.0)

    train_loader = _make_loader(X_train, y_train, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = _make_loader(X_val, y_val, batch_size=batch_size, shuffle=False, seed=seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    start_time = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch.to(device))
            loss = criterion(logits, y_batch.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                logits = model(X_batch.to(device))
                loss = criterion(logits, y_batch.to(device))
                val_loss_sum += float(loss.item()) * X_batch.shape[0]
                n_val += X_batch.shape[0]
        val_loss = val_loss_sum / max(1, n_val)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

        if time.perf_counter() - start_time > budget_seconds:
            break

    train_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    model.to(torch.device("cpu"))
    return float(train_seconds)


def _result_line(result: dict) -> str:
    return "AUTORESEARCH_RESULT " + json.dumps(result, sort_keys=True, separators=(",", ":"))


def main() -> int:
    args = parse_args()
    ensure_layout()
    _set_reproducible_seed(args.seed)

    missing = bci2a_missing_files()
    if missing:
        print("BCI2a data is incomplete. Missing files:", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        print(_result_line({"status": "missing_data", "dataset": args.dataset, "subject": args.subject}))
        return 2

    print(f"BCI2a data found in {BCI2A_DIR}", file=sys.stderr)
    data = load_bci2a_subject(args.subject, seed=args.seed)
    # Held-out AxxE labels stay inside the evaluator. Editable model.py receives
    # masked test labels during preprocessing and cannot train on AxxE labels.
    masked_test_labels = np.full_like(data.y_test, fill_value=-1)
    X_train, y_train, X_val, y_val, X_test, _ignored_test_labels = candidate_model.preprocess_epochs(
        data.X_train,
        data.y_train,
        data.X_val,
        data.y_val,
        data.X_test,
        masked_test_labels,
        data.sfreq,
    )
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)
    y_test = data.y_test

    expected_shape = (BCI2A_N_EEG_CHANNELS, data.X_train.shape[2])
    for split_name, X in [("train", X_train), ("validation", X_val), ("test", X_test)]:
        if X.ndim != 3 or X.shape[1:] != expected_shape:
            raise ValueError(f"{split_name} split has shape {X.shape}; expected (*, {expected_shape[0]}, {expected_shape[1]})")
    for split_name, y, expected_len in [
        ("train", y_train, X_train.shape[0]),
        ("validation", y_val, X_val.shape[0]),
        ("test", y_test, X_test.shape[0]),
    ]:
        if y.ndim != 1 or y.shape[0] != expected_len:
            raise ValueError(f"{split_name} labels have shape {y.shape}; expected ({expected_len},)")

    net = candidate_model.build_model(
        n_channels=X_train.shape[1],
        n_classes=len(BCI2A_CLASSES),
        sfreq=data.sfreq,
        input_samples=X_train.shape[2],
    )
    if not isinstance(net, nn.Module):
        raise TypeError("model.build_model(...) must return a torch.nn.Module")

    cfg = _training_config(args.smoke)
    train_seconds = _train_model(
        net,
        X_train,
        y_train,
        X_val,
        y_val,
        cfg,
        budget_seconds=max(1.0, args.budget_minutes * 60.0),
        seed=args.seed,
    )
    val_pred = predict_classes(net, X_val)
    test_pred = predict_classes(net, X_test)
    latency_ms = measure_latency_ms(net, torch.from_numpy(X_test[:1].astype("float32", copy=False)))
    val_metrics = classification_metrics(y_val, val_pred, latency_ms)
    test_metrics = classification_metrics(y_test, test_pred, latency_ms)
    assert_guardrails(test_metrics, train_seconds)

    result = {
        "status": "ok",
        "dataset": args.dataset,
        "subject": args.subject,
        "val_accuracy": val_metrics.accuracy,
        "val_kappa": val_metrics.kappa,
        "test_accuracy": test_metrics.accuracy,
        "test_kappa": test_metrics.kappa,
        "latency_ms": latency_ms,
        "train_seconds": train_seconds,
    }
    print(_result_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
