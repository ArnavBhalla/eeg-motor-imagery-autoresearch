"""Immutable data preparation for EEG motor imagery AutoResearch.

This file defines canonical dataset locations and split policy. The autonomous
agent must not edit this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BCI2A_DIR = RAW_DIR / "bci_comp_iv_2a"
PHYSIONET_DIR = RAW_DIR / "physionet_eegmmidb"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = PROJECT_ROOT / "splits"

BCI2A_SUBJECTS = tuple(range(1, 10))
BCI2A_CLASSES = ("left_hand", "right_hand", "feet", "tongue")


@dataclass(frozen=True)
class DatasetPaths:
    bci2a_dir: Path = BCI2A_DIR
    physionet_dir: Path = PHYSIONET_DIR
    processed_dir: Path = PROCESSED_DIR
    splits_dir: Path = SPLITS_DIR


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


if __name__ == "__main__":
    ensure_layout()
    missing = bci2a_missing_files()
    if missing:
        print("Missing BCI2a files:")
        for path in missing:
            print(path)
    else:
        print("BCI2a expected files are present.")
