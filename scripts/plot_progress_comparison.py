#!/usr/bin/env python3
"""Plot the paper-style three-method error difference over progress."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_column(path: Path, column: str) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    frames = np.asarray([int(row["frame_index"]) for row in rows])
    if not np.array_equal(frames, np.arange(len(rows))):
        raise ValueError(f"{path}: frame order is not contiguous")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite values")
    return values


BLOCK_SIZE = 160
Y_MIN_MM = -16.0
Y_MAX_MM = 6.0


def progress_blocks(
    values: np.ndarray,
    block_size: int = BLOCK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return equally spaced progress positions and 160-frame block means."""
    edges = np.concatenate(
        (
            np.arange(0, len(values), block_size, dtype=np.int64),
            np.asarray([len(values)], dtype=np.int64),
        )
    )
    means = np.asarray(
        [values[start:end].mean() for start, end in zip(edges[:-1], edges[1:])]
    )
    return np.linspace(0.0, 100.0, len(means)), means


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", type=Path)
    parser.add_argument("no_motion_csv", type=Path)
    parser.add_argument("ours_csv", type=Path)
    parser.add_argument("--output-png", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    args = parser.parse_args()
    if args.block_size <= 0:
        raise ValueError("block_size must be positive")

    reference = {
        metric: read_column(args.reference_csv, f"{metric}_mm")
        for metric in ("mpjpe", "pa_mpjpe")
    }
    no_motion = {
        metric: read_column(args.no_motion_csv, f"{metric}_mm")
        for metric in ("mpjpe", "pa_mpjpe")
    }
    ours = {
        metric: read_column(args.ours_csv, f"{metric}_mm")
        for metric in ("mpjpe", "pa_mpjpe")
    }
    if not (
        len(reference["mpjpe"])
        == len(no_motion["mpjpe"])
        == len(ours["mpjpe"])
    ):
        raise ValueError("method coverage differs")

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for axis, metric, label in zip(
        axes,
        ("pa_mpjpe", "mpjpe"),
        ("PA-MPJPE", "MPJPE"),
    ):
        progress, no_motion_mean = progress_blocks(
            no_motion[metric] - reference[metric],
            block_size=args.block_size,
        )
        _, ours_mean = progress_blocks(
            ours[metric] - reference[metric],
            block_size=args.block_size,
        )
        axis.axhline(0.0, color="#18a558", linewidth=2.2, label="w/o Continuous Adaptation")
        axis.plot(
            progress,
            no_motion_mean,
            color="#e53935",
            linewidth=1.8,
            label="w/o Motion Discretization",
        )
        axis.plot(
            progress,
            ours_mean,
            color="#1e4ed8",
            linewidth=1.8,
            label="Ours Full",
        )
        if min(float(no_motion_mean.min()), float(ours_mean.min())) < Y_MIN_MM:
            raise ValueError("plot data exceeds the fixed lower y-limit")
        if max(float(no_motion_mean.max()), float(ours_mean.max())) > Y_MAX_MM:
            raise ValueError("plot data exceeds the fixed upper y-limit")
        axis.set_ylim(Y_MIN_MM, Y_MAX_MM)
        axis.set_yticks(np.arange(Y_MIN_MM, Y_MAX_MM + 0.1, 2.0))
        axis.set_xlim(0.0, 100.0)
        axis.set_xticks(np.arange(0.0, 100.1, 20.0))
        axis.set_ylabel(f"Error Diff. - {label} (mm)")
        axis.grid(alpha=0.2)
        axis.legend(
            loc="lower left",
            fontsize=7,
            framealpha=0.82,
            borderpad=0.3,
            handlelength=1.8,
            labelspacing=0.25,
        )
    axes[1].set_xlabel("Adaptation progress relative to recording length (%)")
    figure.suptitle("Error difference versus adaptation progress")
    figure.tight_layout()
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_png, dpi=180)
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
