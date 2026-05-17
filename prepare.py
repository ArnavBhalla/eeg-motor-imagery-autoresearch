"""Immutable data preparation for EEG motor imagery AutoResearch.

This file defines canonical dataset locations, BCI2a loading, and split policy.
After the benchmark harness is accepted, this file is frozen: AutoResearch
agents may edit only ``model.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BCI2A_DIR = RAW_DIR / "bci_comp_iv_2a"
PHYSIONET_DIR = RAW_DIR / "physionet_eegmmidb"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "splits"

BCI2A_SUBJECTS = tuple(range(1, 10))
BCI2A_CLASSES = ("left_hand", "right_hand", "feet", "tongue")
BCI2A_N_EEG_CHANNELS = 22
BCI2A_WINDOW_SECONDS = (0.5, 4.0)
BCI2A_VALIDATION_FRACTION = 0.25
BCI2A_SPLIT_SEED = 20240517


@dataclass(frozen=True)
class DatasetPaths:
    bci2a_dir: Path = BCI2A_DIR
    physionet_dir: Path = PHYSIONET_DIR
    processed_dir: Path = PROCESSED_DIR
    splits_dir: Path = SPLITS_DIR


@dataclass(frozen=True)
class BCI2ABenchmarkData:
    """Subject-specific BCI2a arrays produced by the frozen evaluator."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    sfreq: float
    class_names: tuple[str, ...]
    window_seconds: tuple[float, float]


def ensure_layout() -> None:
    for path in [RAW_DIR, BCI2A_DIR, PHYSIONET_DIR, PROCESSED_DIR, SPLITS_DIR, PROJECT_ROOT / "artifacts", PROJECT_ROOT / "reports"]:
        path.mkdir(parents=True, exist_ok=True)


def bci2a_expected_files() -> list[Path]:
    files: list[Path] = []
    for subject in BCI2A_SUBJECTS:
        files.append(BCI2A_DIR / f"A{subject:02d}T.mat")
        files.append(BCI2A_DIR / f"A{subject:02d}E.mat")
    return files


def bci2a_missing_files() -> list[Path]:
    return [p for p in bci2a_expected_files() if not p.exists()]


# ---------------------------------------------------------------------------
# IMMUTABLE EVALUATOR CODE: BCI Competition IV 2a loading and split policy.
# Do not change this section during AutoResearch. AxxE is test-only and is
# never used for fitting preprocessing, validation selection, or training.
# ---------------------------------------------------------------------------


def _subject_file(subject: int, session: str) -> Path:
    if subject not in BCI2A_SUBJECTS:
        raise ValueError(f"BCI2a subject must be in 1..9, got {subject}")
    if session not in {"T", "E"}:
        raise ValueError(f"BCI2a session must be 'T' or 'E', got {session!r}")
    return BCI2A_DIR / f"A{subject:02d}{session}.mat"


def _extract_bci2a_epochs(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract labeled 4-class MI trials from one BNCI-format BCI2a MAT file.

    The BNCI 001-2014 files store nine runs. The first three are EOG/open-loop
    runs without MI labels; runs 3-8 contain 48 cued motor-imagery trials each.
    ``trial`` marks cue onset in MATLAB's 1-based indexing. We use 0.5-4.0 s
    post-cue, the canonical motor-imagery response window used by many BCI2a
    baselines, and the first 22 channels, which are EEG. The final 3 channels
    are EOG and are intentionally excluded.
    """

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    runs = np.atleast_1d(mat["data"])
    epochs: list[np.ndarray] = []
    labels: list[int] = []
    sfreq: float | None = None

    for run in runs:
        trial_positions = np.asarray(getattr(run, "trial", []), dtype=np.int64).reshape(-1)
        run_labels = np.asarray(getattr(run, "y", []), dtype=np.int64).reshape(-1)
        if trial_positions.size == 0 or run_labels.size == 0:
            continue
        if trial_positions.shape[0] != run_labels.shape[0]:
            raise ValueError(f"Malformed BCI2a run in {path}: trial/y length mismatch")

        X_continuous = np.asarray(run.X, dtype=np.float32)
        run_sfreq = float(run.fs)
        if sfreq is None:
            sfreq = run_sfreq
        elif run_sfreq != sfreq:
            raise ValueError(f"Mixed sample rates in {path}: {sfreq} and {run_sfreq}")

        start_offset = int(round(BCI2A_WINDOW_SECONDS[0] * run_sfreq))
        stop_offset = int(round(BCI2A_WINDOW_SECONDS[1] * run_sfreq))
        for trial_start_matlab, label in zip(trial_positions, run_labels, strict=True):
            trial_start = int(trial_start_matlab) - 1
            start = trial_start + start_offset
            stop = trial_start + stop_offset
            if start < 0 or stop > X_continuous.shape[0]:
                raise ValueError(f"BCI2a trial window exceeds run bounds in {path}")
            if label < 1 or label > len(BCI2A_CLASSES):
                raise ValueError(f"Unexpected BCI2a class label {label} in {path}")
            epoch = X_continuous[start:stop, :BCI2A_N_EEG_CHANNELS].T
            epochs.append(epoch)
            labels.append(int(label) - 1)

    if sfreq is None or not epochs:
        raise ValueError(f"No labeled BCI2a MI trials found in {path}")
    X = np.stack(epochs).astype(np.float32, copy=False)
    y = np.asarray(labels, dtype=np.int64)
    expected_samples = int(round((BCI2A_WINDOW_SECONDS[1] - BCI2A_WINDOW_SECONDS[0]) * sfreq))
    if X.shape[1:] != (BCI2A_N_EEG_CHANNELS, expected_samples):
        raise ValueError(f"Unexpected BCI2a epoch shape {X.shape} in {path}")
    return X, y, sfreq


def _assert_class_coverage(y: np.ndarray, split_name: str) -> None:
    observed = set(np.unique(y).tolist())
    expected = set(range(len(BCI2A_CLASSES)))
    if observed != expected:
        raise ValueError(f"{split_name} split has classes {sorted(observed)}, expected {sorted(expected)}")


def load_bci2a_subject(subject: int, seed: int = BCI2A_SPLIT_SEED) -> BCI2ABenchmarkData:
    """Load one subject using the frozen train/validation/test protocol."""

    train_file = _subject_file(subject, "T")
    eval_file = _subject_file(subject, "E")
    X_train_full, y_train_full, train_sfreq = _extract_bci2a_epochs(train_file)
    X_test, y_test, test_sfreq = _extract_bci2a_epochs(eval_file)
    if train_sfreq != test_sfreq:
        raise ValueError(f"Train/eval sample-rate mismatch for subject {subject}")

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=BCI2A_VALIDATION_FRACTION,
        random_state=seed,
    )
    train_idx, val_idx = next(splitter.split(X_train_full, y_train_full))
    X_train = X_train_full[train_idx]
    y_train = y_train_full[train_idx]
    X_val = X_train_full[val_idx]
    y_val = y_train_full[val_idx]

    for split_name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        _assert_class_coverage(y, split_name)

    return BCI2ABenchmarkData(
        X_train=X_train.astype(np.float32, copy=False),
        y_train=y_train.astype(np.int64, copy=False),
        X_val=X_val.astype(np.float32, copy=False),
        y_val=y_val.astype(np.int64, copy=False),
        X_test=X_test.astype(np.float32, copy=False),
        y_test=y_test.astype(np.int64, copy=False),
        sfreq=float(train_sfreq),
        class_names=BCI2A_CLASSES,
        window_seconds=BCI2A_WINDOW_SECONDS,
    )


if __name__ == "__main__":
    ensure_layout()
    missing = bci2a_missing_files()
    if missing:
        print("Missing BCI2a files:")
        for path in missing:
            print(path)
    else:
        print("BCI2a expected files are present.")
