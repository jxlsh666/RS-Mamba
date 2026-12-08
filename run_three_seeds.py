#!/usr/bin/env python
"""Run the two matched models for seeds 2021--2023."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from train import DATASETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True, choices=DATASETS)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output", default="./outputs")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scan-backend", choices=("auto", "reference", "cuda"), default="auto")
    args = parser.parse_args()
    for dataset in args.datasets:
        for seed in (2021, 2022, 2023):
            for variant in ("rs_mamba", "native"):
                command = [
                    sys.executable, str(Path(__file__).resolve().with_name("train.py")), "--dataset", dataset,
                    "--variant", variant, "--seed", str(seed),
                    "--data-root", args.data_root, "--output", args.output,
                    "--workers", str(args.workers), "--scan-backend", args.scan_backend,
                ]
                if args.cpu:
                    command.append("--cpu")
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
