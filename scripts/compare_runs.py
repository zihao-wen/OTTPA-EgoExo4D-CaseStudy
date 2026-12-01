#!/usr/bin/env python3
"""Validate and summarize baseline versus adapted per-frame metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_COLUMNS = ("frame_index", "mpjpe_mm", "pa_mpjpe_mm")


def read_metrics(path: Path) -> list[dict[str, float | int]]:
    """Read and validate one per-frame metric CSV."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"{path} is missing columns: {sorted(missing_columns)}"
            )
        rows = []
        seen_frames = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                frame = int(row["frame_index"])
                mpjpe = float(row["mpjpe_mm"])
                pa_mpjpe = float(row["pa_mpjpe_mm"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid numeric value") from exc
            if frame < 0:
                raise ValueError(f"{path}:{line_number}: frame_index must be non-negative")
            if frame in seen_frames:
                raise ValueError(f"{path}:{line_number}: duplicate frame {frame}")
            if not math.isfinite(mpjpe) or not math.isfinite(pa_mpjpe):
                raise ValueError(f"{path}:{line_number}: non-finite metric")
            if mpjpe < 0 or pa_mpjpe < 0:
                raise ValueError(f"{path}:{line_number}: metric must be non-negative")
            seen_frames.add(frame)
            rows.append(
                {
                    "frame_index": frame,
                    "mpjpe_mm": mpjpe,
                    "pa_mpjpe_mm": pa_mpjpe,
                }
            )
    if not rows:
        raise ValueError(f"{path} has no metric rows")
    return rows


def summarize_runs(
    baseline: list[dict[str, float | int]],
    adapted: list[dict[str, float | int]],
    block_size: int = 160,
    frame_origin: int = 0,
) -> dict[str, Any]:
    """Require frame-for-frame coverage and compute aggregate improvements."""
    baseline_frames = [int(row["frame_index"]) for row in baseline]
    adapted_frames = [int(row["frame_index"]) for row in adapted]
    if baseline_frames != adapted_frames:
        raise ValueError("baseline and adapted frame indices differ or are reordered")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    blocks: dict[int, dict[str, list[float]]] = {}
    baseline_mpjpe = []
    baseline_pa = []
    adapted_mpjpe = []
    adapted_pa = []
    for base_row, adapted_row in zip(baseline, adapted):
        frame = int(base_row["frame_index"])
        block = (frame - frame_origin) // block_size
        if block < 0:
            raise ValueError("frame_origin must not exceed the first frame index")
        block_values = blocks.setdefault(
            block,
            {"baseline_mpjpe": [], "baseline_pa": [], "adapted_mpjpe": [], "adapted_pa": []},
        )
        values = {
            "baseline_mpjpe": float(base_row["mpjpe_mm"]),
            "baseline_pa": float(base_row["pa_mpjpe_mm"]),
            "adapted_mpjpe": float(adapted_row["mpjpe_mm"]),
            "adapted_pa": float(adapted_row["pa_mpjpe_mm"]),
        }
        for key, value in values.items():
            block_values[key].append(value)
        baseline_mpjpe.append(values["baseline_mpjpe"])
        baseline_pa.append(values["baseline_pa"])
        adapted_mpjpe.append(values["adapted_mpjpe"])
        adapted_pa.append(values["adapted_pa"])

    block_summary = []
    for block_id, values in sorted(blocks.items()):
        baseline_block_mpjpe = sum(values["baseline_mpjpe"]) / len(
            values["baseline_mpjpe"]
        )
        adapted_block_mpjpe = sum(values["adapted_mpjpe"]) / len(
            values["adapted_mpjpe"]
        )
        block_summary.append(
            {
                "block_id": block_id,
                "frame_count": len(values["baseline_mpjpe"]),
                "baseline_mpjpe_mm": baseline_block_mpjpe,
                "adapted_mpjpe_mm": adapted_block_mpjpe,
                "mpjpe_delta_mm": adapted_block_mpjpe - baseline_block_mpjpe,
                "baseline_pa_mpjpe_mm": sum(values["baseline_pa"])
                / len(values["baseline_pa"]),
                "adapted_pa_mpjpe_mm": sum(values["adapted_pa"])
                / len(values["adapted_pa"]),
            }
        )

    baseline_mean_mpjpe = sum(baseline_mpjpe) / len(baseline_mpjpe)
    adapted_mean_mpjpe = sum(adapted_mpjpe) / len(adapted_mpjpe)
    baseline_mean_pa = sum(baseline_pa) / len(baseline_pa)
    adapted_mean_pa = sum(adapted_pa) / len(adapted_pa)
    baseline_mpjpe_array = np.asarray(baseline_mpjpe, dtype=np.float64)
    adapted_mpjpe_array = np.asarray(adapted_mpjpe, dtype=np.float64)
    baseline_pa_array = np.asarray(baseline_pa, dtype=np.float64)
    adapted_pa_array = np.asarray(adapted_pa, dtype=np.float64)
    paired_mpjpe_delta = adapted_mpjpe_array - baseline_mpjpe_array
    paired_pa_delta = adapted_pa_array - baseline_pa_array
    return {
        "valid": True,
        "frame_count": len(baseline_frames),
        "first_frame": baseline_frames[0],
        "last_frame": baseline_frames[-1],
        "block_size": block_size,
        "baseline_mpjpe_mm": baseline_mean_mpjpe,
        "adapted_mpjpe_mm": adapted_mean_mpjpe,
        "mpjpe_delta_mm": adapted_mean_mpjpe - baseline_mean_mpjpe,
        "mpjpe_relative_improvement_pct": (
            100.0 * (baseline_mean_mpjpe - adapted_mean_mpjpe) / baseline_mean_mpjpe
        ),
        "baseline_mpjpe_p95_mm": float(np.percentile(baseline_mpjpe_array, 95)),
        "adapted_mpjpe_p95_mm": float(np.percentile(adapted_mpjpe_array, 95)),
        "paired_mpjpe_delta_p05_mm": float(np.percentile(paired_mpjpe_delta, 5)),
        "paired_mpjpe_delta_p50_mm": float(np.percentile(paired_mpjpe_delta, 50)),
        "paired_mpjpe_delta_p95_mm": float(np.percentile(paired_mpjpe_delta, 95)),
        "adapted_mpjpe_better_frame_fraction": float(
            np.mean(paired_mpjpe_delta < 0)
        ),
        "baseline_pa_mpjpe_mm": baseline_mean_pa,
        "adapted_pa_mpjpe_mm": adapted_mean_pa,
        "pa_mpjpe_delta_mm": adapted_mean_pa - baseline_mean_pa,
        "pa_mpjpe_relative_improvement_pct": (
            100.0 * (baseline_mean_pa - adapted_mean_pa) / baseline_mean_pa
        ),
        "baseline_pa_mpjpe_p95_mm": float(np.percentile(baseline_pa_array, 95)),
        "adapted_pa_mpjpe_p95_mm": float(np.percentile(adapted_pa_array, 95)),
        "paired_pa_mpjpe_delta_p05_mm": float(np.percentile(paired_pa_delta, 5)),
        "paired_pa_mpjpe_delta_p50_mm": float(np.percentile(paired_pa_delta, 50)),
        "paired_pa_mpjpe_delta_p95_mm": float(np.percentile(paired_pa_delta, 95)),
        "adapted_pa_mpjpe_better_frame_fraction": float(
            np.mean(paired_pa_delta < 0)
        ),
        "blocks_with_mpjpe_regression": int(
            sum(row["mpjpe_delta_mm"] > 0 for row in block_summary)
        ),
        "blocks_with_pa_mpjpe_regression": int(
            sum(
                row["adapted_pa_mpjpe_mm"] > row["baseline_pa_mpjpe_mm"]
                for row in block_summary
            )
        ),
        "per_block": block_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate baseline/adapted per-frame metric coverage."
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("adapted", type=Path)
    parser.add_argument("--block-size", type=int, default=160)
    parser.add_argument("--frame-origin", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    summary = summarize_runs(
        read_metrics(args.baseline),
        read_metrics(args.adapted),
        block_size=args.block_size,
        frame_origin=args.frame_origin,
    )
    print(json.dumps(summary, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
