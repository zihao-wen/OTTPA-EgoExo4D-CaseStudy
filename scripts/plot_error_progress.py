#!/usr/bin/env python3
"""Plot baseline and adapted errors across 160-frame stream blocks."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402

from compare_runs import read_metrics, summarize_runs  # noqa: E402


def write_block_csv(path: Path, summary: dict) -> None:
    blocks = summary["per_block"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(blocks[0]))
        writer.writeheader()
        writer.writerows(blocks)


def plot_errors(summary: dict, destination: Path) -> None:
    blocks = summary["per_block"]
    block_ids = [row["block_id"] for row in blocks]
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes[0].plot(
        block_ids,
        [row["baseline_mpjpe_mm"] for row in blocks],
        marker="o",
        label="Frozen baseline",
    )
    axes[0].plot(
        block_ids,
        [row["adapted_mpjpe_mm"] for row in blocks],
        marker="o",
        label="Adapted",
    )
    axes[0].set_ylabel("MPJPE (mm)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        block_ids,
        [row["baseline_pa_mpjpe_mm"] for row in blocks],
        marker="o",
        label="Frozen baseline",
    )
    axes[1].plot(
        block_ids,
        [row["adapted_pa_mpjpe_mm"] for row in blocks],
        marker="o",
        label="Adapted",
    )
    axes[1].set_xlabel("160-frame block index")
    axes[1].set_ylabel("PA-MPJPE (mm)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.suptitle("Tracking error over stream progress")
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plot per-block baseline and adapted tracking errors."
    )
    parser.add_argument("baseline_csv", type=Path)
    parser.add_argument("adapted_csv", type=Path)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--block-size", type=int, default=160)
    parser.add_argument("--frame-origin", type=int, default=0)
    args = parser.parse_args()

    summary = summarize_runs(
        read_metrics(args.baseline_csv),
        read_metrics(args.adapted_csv),
        block_size=args.block_size,
        frame_origin=args.frame_origin,
    )
    plot_errors(summary, args.output_png)
    if args.output_csv:
        write_block_csv(args.output_csv, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
