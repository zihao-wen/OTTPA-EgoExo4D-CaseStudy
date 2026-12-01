#!/usr/bin/env python3
"""Export official adapted-result NPZ files to the common per-frame CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np


FRAME_PATTERN = re.compile(r"frame_(\d+)\.jpg$")


def path_key(path: str) -> str:
    """Return the stable take/camera/frame suffix used by official results."""
    parts = Path(path).parts
    if len(parts) < 3:
        raise ValueError(f"cannot identify take/camera/frame suffix from {path}")
    return "/".join(parts[-3:])


def load_frame_manifest(path: Path) -> dict[str, int]:
    """Map take/camera/frame suffixes to globally ordered stream indices.

    The manifest's ``frame_index`` is take-local. Its row order defines the
    concatenated stream order required for baseline/adapted alignment.
    """
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"frame_index", "image_path"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        mapping: dict[str, int] = {}
        for stream_index, row in enumerate(reader):
            line_number = stream_index + 2
            try:
                frame_index = int(row["frame_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid frame_index"
                ) from exc
            if frame_index < 0:
                raise ValueError(
                    f"{path}:{line_number}: frame_index must be non-negative"
                )
            key = path_key(row["image_path"])
            if key in mapping:
                raise ValueError(f"{path}:{line_number}: duplicate image path {key}")
            mapping[key] = stream_index
    if not mapping:
        raise ValueError(f"{path} has no frame rows")
    return mapping


def frame_index_from_path(
    path: str, frame_manifest: Mapping[str, int] | None = None
) -> int:
    if frame_manifest is not None:
        key = path_key(path)
        if key not in frame_manifest:
            raise ValueError(f"frame path is absent from the manifest: {key}")
        return frame_manifest[key]
    match = FRAME_PATTERN.search(path)
    if match is None:
        raise ValueError(f"cannot parse frame index from {path}")
    return int(match.group(1))


def read_result_npz(
    path: Path, frame_manifest: Mapping[str, int] | None = None
) -> list[dict[str, float | int | str]]:
    """Read one official per-sequence result archive."""
    with np.load(path, allow_pickle=False) as data:
        required = (
            "framewise_hmr_mpjpe",
            "framewise_hmr_pa-mpjpe",
            "framewise_path",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"{path} is missing keys: {missing}")
        mpjpe = np.asarray(data["framewise_hmr_mpjpe"], dtype=np.float64)
        pa_mpjpe = np.asarray(data["framewise_hmr_pa-mpjpe"], dtype=np.float64)
        paths = np.asarray(data["framewise_path"], dtype=str)

    if not (mpjpe.shape == pa_mpjpe.shape == paths.shape) or mpjpe.ndim != 1:
        raise ValueError(f"inconsistent result shapes in {path}")

    rows = []
    for frame_path, frame_mpjpe, frame_pa in zip(paths, mpjpe, pa_mpjpe):
        if frame_mpjpe < 0 or frame_pa < 0:
            continue
        if not math.isfinite(frame_mpjpe) or not math.isfinite(frame_pa):
            raise ValueError(f"non-finite metric in {path}")
        rows.append(
            {
                "frame_index": frame_index_from_path(
                    str(frame_path), frame_manifest
                ),
                "mpjpe_mm": float(frame_mpjpe),
                "pa_mpjpe_mm": float(frame_pa),
                "image_path": str(frame_path),
            }
        )
    return rows


def collect_results(
    result_dir: Path,
    frame_manifest: Mapping[str, int] | None = None,
) -> list[dict[str, float | int | str]]:
    rows = []
    for path in sorted(result_dir.glob("*.npz")):
        rows.extend(read_result_npz(path, frame_manifest))
    if not rows:
        raise ValueError(f"no evaluated frames found under {result_dir}")
    rows.sort(key=lambda row: int(row["frame_index"]))
    frames = [int(row["frame_index"]) for row in rows]
    if len(frames) != len(set(frames)):
        raise ValueError("duplicate frame indices across adapted result files")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert official adapted-result NPZ files to metrics CSV."
    )
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument(
        "--frame-manifest",
        type=Path,
        help="CSV mapping take/camera/frame paths to global stream indices",
    )
    args = parser.parse_args()
    manifest = (
        load_frame_manifest(args.frame_manifest)
        if args.frame_manifest is not None
        else None
    )
    rows = collect_results(args.result_dir, manifest)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("frame_index", "mpjpe_mm", "pa_mpjpe_mm", "image_path"),
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "frame_count": len(rows),
        "first_frame": int(rows[0]["frame_index"]),
        "last_frame": int(rows[-1]["frame_index"]),
        "mpjpe_mm": float(np.mean([row["mpjpe_mm"] for row in rows])),
        "pa_mpjpe_mm": float(np.mean([row["pa_mpjpe_mm"] for row in rows])),
    }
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
