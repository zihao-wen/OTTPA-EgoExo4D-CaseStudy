#!/usr/bin/env python3
"""Summarize measured block latency and peak GPU memory."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def summarize_profile(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("profile must contain at least one block")
    seconds = np.asarray([float(row["seconds"]) for row in rows], dtype=np.float64)
    frames = np.asarray([int(row["frame_count"]) for row in rows], dtype=np.int64)
    memory = np.asarray(
        [float(row["peak_memory_mb"]) for row in rows], dtype=np.float64
    )
    if (
        not np.isfinite(seconds).all()
        or not np.isfinite(memory).all()
        or (seconds < 0).any()
        or (frames <= 0).any()
        or (memory < 0).any()
    ):
        raise ValueError("profile values must be finite and non-negative")
    per_frame_ms = 1000.0 * seconds / frames
    total_seconds = float(seconds.sum())
    total_frames = int(frames.sum())
    return {
        "blocks": len(rows),
        "frames": total_frames,
        "total_seconds": total_seconds,
        "throughput_frames_per_second": total_frames / total_seconds,
        "block_seconds_mean": float(seconds.mean()),
        "block_seconds_p50": float(np.percentile(seconds, 50)),
        "block_seconds_p95": float(np.percentile(seconds, 95)),
        "block_seconds_max": float(seconds.max()),
        "latency_ms_per_frame_mean": float(per_frame_ms.mean()),
        "latency_ms_per_frame_p95": float(np.percentile(per_frame_ms, 95)),
        "peak_memory_mb_max": float(memory.max()),
        "peak_memory_mb_p95": float(np.percentile(memory, 95)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize block profiling data.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--json", type=Path)
    source.add_argument("--csv", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.json is not None:
        rows = json.loads(args.json.read_text(encoding="utf-8"))
    else:
        with args.csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    summary = summarize_profile(rows)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if math.isfinite(float(summary["total_seconds"])) else 1


if __name__ == "__main__":
    raise SystemExit(main())
