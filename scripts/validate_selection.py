#!/usr/bin/env python3
"""Validate a single-participant basketball stream selection record."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml


FPS = 30
BLOCK_SIZE = 160
MIN_STREAM_FRAMES = 5 * 60 * FPS
MAX_STREAM_FRAMES = 10 * 60 * FPS
SUPPORTED_DETECTORS = {"openpose", "vitpose"}
CAMERA_PATTERN = re.compile(r"^cam0[1-4]$")


def _is_integer(value: Any) -> bool:
    return type(value) is int


def validate_selection_record(record: Any) -> tuple[list[str], dict[str, Any]]:
    """Return validation errors and a machine-readable stream summary."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a YAML mapping"], {}

    participant_uid = record.get("participant_uid")
    if not _is_integer(participant_uid) or participant_uid < 0:
        errors.append("participant_uid must be a non-negative integer")

    if record.get("scenario") != "Basketball":
        errors.append("scenario must be exactly 'Basketball'")

    detector = record.get("detector_2d")
    if detector not in SUPPORTED_DETECTORS:
        errors.append(
            "detector_2d must be one of " + ", ".join(sorted(SUPPORTED_DETECTORS))
        )

    segments = record.get("segments")
    if not isinstance(segments, list) or not segments:
        errors.append("segments must be a non-empty list")
        segments = []

    normalized_segments: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        prefix = f"segments[{index}]"
        if not isinstance(segment, dict):
            errors.append(f"{prefix} must be a mapping")
            continue

        take_name = segment.get("take_name")
        take_uid = segment.get("take_uid")
        camera = segment.get("camera")
        start = segment.get("start_frame")
        end = segment.get("end_frame_exclusive")

        if not isinstance(take_name, str) or not take_name.strip():
            errors.append(f"{prefix}.take_name must be a non-empty string")
        if not isinstance(take_uid, str) or not take_uid.strip():
            errors.append(f"{prefix}.take_uid must be a non-empty string")
        if not isinstance(camera, str) or not CAMERA_PATTERN.fullmatch(camera):
            errors.append(f"{prefix}.camera must match cam01 through cam04")
        if not _is_integer(start) or start < 0:
            errors.append(f"{prefix}.start_frame must be a non-negative integer")
        if not _is_integer(end):
            errors.append(f"{prefix}.end_frame_exclusive must be an integer")

        if not (_is_integer(start) and _is_integer(end) and start >= 0 and end > start):
            continue

        frame_count = end - start
        if frame_count < BLOCK_SIZE:
            errors.append(
                f"{prefix} has {frame_count} frames; each segment needs at least "
                f"{BLOCK_SIZE} contiguous frames"
            )

        normalized_segments.append(
            {
                "take_name": take_name,
                "take_uid": take_uid,
                "camera": camera,
                "start_frame": start,
                "end_frame_exclusive": end,
                "frame_count": frame_count,
                "complete_blocks": frame_count // BLOCK_SIZE,
            }
        )

    grouped: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for segment in normalized_segments:
        key = (segment["take_uid"], segment["camera"])
        grouped.setdefault(key, []).append(
            (segment["start_frame"], segment["end_frame_exclusive"])
        )
    for (take_uid, camera), intervals in grouped.items():
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1]:
                errors.append(
                    f"overlapping intervals for take_uid={take_uid}, camera={camera}: "
                    f"{previous} and {current}"
                )

    total_frames = sum(segment["frame_count"] for segment in normalized_segments)
    complete_blocks = sum(segment["complete_blocks"] for segment in normalized_segments)
    if not MIN_STREAM_FRAMES <= total_frames <= MAX_STREAM_FRAMES:
        errors.append(
            f"total_frames must be between {MIN_STREAM_FRAMES} and "
            f"{MAX_STREAM_FRAMES}; got {total_frames}"
        )
    if complete_blocks < 2:
        errors.append(
            f"selection must contain at least two complete {BLOCK_SIZE}-frame blocks; "
            f"got {complete_blocks}"
        )

    summary = {
        "valid": not errors,
        "participant_uid": participant_uid,
        "scenario": record.get("scenario"),
        "detector_2d": detector,
        "fps": FPS,
        "block_size": BLOCK_SIZE,
        "total_frames": total_frames,
        "duration_seconds": total_frames / FPS,
        "complete_blocks": complete_blocks,
        "segments": normalized_segments,
        "errors": errors,
    }
    return errors, summary


def load_selection_record(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Project 2 basketball selection record."
    )
    parser.add_argument("record", type=Path, help="YAML selection record")
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional path for the machine-readable validation summary",
    )
    args = parser.parse_args()

    try:
        record = load_selection_record(args.record)
    except (OSError, yaml.YAMLError) as exc:
        print(f"error: cannot read selection record: {exc}", file=sys.stderr)
        return 1

    errors, summary = validate_selection_record(record)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
