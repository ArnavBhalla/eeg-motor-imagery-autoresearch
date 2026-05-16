"""Immutable experiment runner for EEG motor imagery AutoResearch.

This file is intentionally conservative and scaffold-level. It defines the
expected command-line interface and output format for future experiments. The
autonomous agent must not modify this file.

NOTE: The user requested setup only. Do not run experiments unless explicitly
asked. This runner exits with a clear message until dataset-loading code is
finalized for the chosen benchmark files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from prepare import BCI2A_DIR, bci2a_missing_files, ensure_layout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["bci2a", "physionet"], default="bci2a")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--budget-minutes", type=float, default=10.0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_layout()
    if args.dataset == "bci2a":
        missing = bci2a_missing_files()
        if missing:
            print("BCI2a data is incomplete. Missing files:", file=sys.stderr)
            for path in missing:
                print(f"  {path}", file=sys.stderr)
            result = {"status": "missing_data", "dataset": args.dataset, "subject": args.subject}
            print("AUTORESEARCH_RESULT " + json.dumps(result, sort_keys=True))
            return 2
        print(f"BCI2a data found in {BCI2A_DIR}")
    result = {
        "status": "not_implemented_setup_only",
        "dataset": args.dataset,
        "subject": args.subject,
        "message": "Data/file scaffold is present. Implement immutable loader/evaluator before running experiments.",
    }
    print("AUTORESEARCH_RESULT " + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
