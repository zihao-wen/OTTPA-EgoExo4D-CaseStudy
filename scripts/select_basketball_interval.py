#!/usr/bin/env python3
"""Select a contiguous annotated interval from one Ego-Exo4D basketball take."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

import yaml


FPS = 30
MIN_DURATION_SECONDS = 5 * 60
MAX_DURATION_SECONDS = 10 * 60
MIN_3D_JOINTS = 10
REQUIRED_3D_JOINTS = ("right-hip", "left-hip")


def _has_finite_coordinate(value: Any, axes: tuple[str, ...]) -> bool:
    if not isinstance(value, dict):
        return False
    try:
        return all(math.isfinite(float(value[axis])) for axis in axes)
    except (KeyError, TypeError, ValueError):
        return False


def valid_frame_indices(
    pose_data: dict[str, Any],
    detector_data: dict[str, Any],
    camera: str,
    min_3d_joints: int = MIN_3D_JOINTS,
) -> list[int]:
    """Return frames with camera 2D, sufficient 3D, and detected person data."""
    valid: list[int] = []
    for raw_frame, annotations in pose_data.items():
        try:
            frame = int(raw_frame)
        except (TypeError, ValueError):
            continue
        if not isinstance(annotations, list) or not annotations:
            continue

        annotation = annotations[0]
        annotation_2d = annotation.get("annotation2D", {})
        annotation_3d = annotation.get("annotation3D", {})
        if not isinstance(annotation_2d, dict):
            continue
        camera_2d = annotation_2d.get(camera)
        if not isinstance(camera_2d, dict):
            continue
        if not isinstance(annotation_3d, dict):
            continue
        finite_3d_joints = {
            name
            for name, value in annotation_3d.items()
            if _has_finite_coordinate(value, ("x", "y", "z"))
        }
        if len(finite_3d_joints) < min_3d_joints:
            continue
        if not all(name in finite_3d_joints for name in REQUIRED_3D_JOINTS):
            continue
        if not all(
            _has_finite_coordinate(camera_2d.get(name), ("x", "y"))
            for name in REQUIRED_3D_JOINTS
        ):
            continue

        detection = detector_data.get(str(frame))
        if not isinstance(detection, dict):
            continue
        bbox = detection.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            bbox_values = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in bbox_values):
            continue
        valid.append(frame)

    return sorted(valid)


def contiguous_runs(frame_indices: Iterable[int]) -> list[tuple[int, int]]:
    """Return half-open intervals for runs of consecutive integer frame indices."""
    indices = sorted(set(int(index) for index in frame_indices))
    if not indices:
        return []

    runs: list[tuple[int, int]] = []
    run_start = indices[0]
    previous = indices[0]
    for current in indices[1:]:
        if current != previous + 1:
            runs.append((run_start, previous + 1))
            run_start = current
        previous = current
    runs.append((run_start, previous + 1))
    return runs


def choose_contiguous_interval(
    runs: Iterable[tuple[int, int]], frame_count: int
) -> tuple[int, int] | None:
    """Choose the earliest interval with the requested number of frames."""
    for start, end in runs:
        if end - start >= frame_count:
            return start, start + frame_count
    return None


def _find_existing(paths: Iterable[Path], label: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    attempted = ", ".join(str(path) for path in paths)
    raise FileNotFoundError(f"{label} not found; attempted: {attempted}")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_frame_manifest(path: Path, report: dict[str, Any]) -> None:
    """Write one row per selected source frame."""
    interval = report.get("selected_interval")
    if interval is None:
        raise ValueError("cannot write a frame manifest without a selected interval")
    start, end = interval
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "frame_index",
                "participant_uid",
                "take_uid",
                "take_name",
                "camera",
                "detector_2d",
            )
        )
        for frame in range(start, end):
            writer.writerow(
                (
                    frame,
                    report["participant_uid"],
                    report["take_uid"],
                    report["take_name"],
                    report["camera"],
                    report["detector"],
                )
            )


def _find_take(
    takes_metadata: list[dict[str, Any]],
    participant_uid: int,
    take_uid: str,
) -> dict[str, Any]:
    for take in takes_metadata:
        if take.get("take_uid") != take_uid:
            continue
        if take.get("participant_uid") != participant_uid:
            raise ValueError(
                f"take {take_uid} belongs to participant {take.get('participant_uid')}, "
                f"not {participant_uid}"
            )
        if take.get("parent_task_name") != "Basketball":
            raise ValueError(f"take {take_uid} is not a Basketball take")
        return take
    raise ValueError(f"take {take_uid} not found")


def scan_take(
    data_root: Path,
    takes_metadata: list[dict[str, Any]],
    participant_uid: int,
    take_uid: str,
    camera: str,
    detector: str,
    duration_seconds: int,
) -> dict[str, Any]:
    """Validate source paths and locate a contiguous selected interval."""
    take = _find_take(takes_metadata, participant_uid, take_uid)
    take_name = take.get("take_name")
    if not isinstance(take_name, str) or not take_name:
        raise ValueError(f"take {take_uid} has no take_name")

    ego_pose_root = data_root / "annotations" / "ego_pose"
    pose_path = _find_existing(
        (
            ego_pose_root / split / "body" / "automatic" / f"{take_uid}.json"
            for split in ("train", "val")
        ),
        "pose annotation",
    )
    camera_path = _find_existing(
        (
            ego_pose_root / split / "camera_pose" / f"{take_uid}.json"
            for split in ("train", "val")
        ),
        "camera annotation",
    )
    detector_path = data_root / "misc" / detector / f"{take_name}_{camera}.json"
    if not detector_path.is_file():
        raise FileNotFoundError(f"detector annotation not found: {detector_path}")

    washed_list_path = data_root / "misc" / "washed_trainval.txt"
    if not washed_list_path.is_file():
        raise FileNotFoundError(f"valid sequence list not found: {washed_list_path}")
    washed_tags = {
        line.strip()
        for line in washed_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    sequence_tag = f"{take_name}_{camera}"
    if sequence_tag not in washed_tags:
        raise ValueError(f"sequence {sequence_tag} is absent from washed_trainval.txt")

    root_dir = take.get("root_dir")
    if not isinstance(root_dir, str) or not root_dir:
        raise ValueError(f"take {take_uid} has no root_dir")
    camera_metadata = take.get("frame_aligned_videos", {}).get(camera)
    if not isinstance(camera_metadata, dict):
        raise ValueError(f"take {take_uid} has no video for {camera}")
    camera_video = camera_metadata.get("0", camera_metadata.get(0))
    if not isinstance(camera_video, dict) or "relative_path" not in camera_video:
        raise ValueError(f"take {take_uid}, {camera} has no relative video path")

    take_root = data_root / root_dir
    video_path = take_root / camera_video["relative_path"]
    calibration_path = take_root / "trajectory" / "gopro_calibs.csv"
    if not video_path.is_file():
        raise FileNotFoundError(f"source video not found: {video_path}")
    if not calibration_path.is_file():
        raise FileNotFoundError(f"camera calibration not found: {calibration_path}")

    camera_data = _load_json(camera_path)
    if camera not in camera_data:
        raise ValueError(f"camera {camera} is absent from {camera_path}")

    pose_data = _load_json(pose_path)
    detector_data = _load_json(detector_path)
    frames = valid_frame_indices(pose_data, detector_data, camera)
    runs = contiguous_runs(frames)
    frame_count = duration_seconds * FPS
    selected = choose_contiguous_interval(runs, frame_count)

    return {
        "participant_uid": participant_uid,
        "take_uid": take_uid,
        "take_name": take_name,
        "camera": camera,
        "detector": detector,
        "annotation_path": str(pose_path),
        "camera_path": str(camera_path),
        "detector_path": str(detector_path),
        "video_path": str(video_path),
        "valid_frame_count": len(frames),
        "contiguous_runs": runs,
        "requested_frames": frame_count,
        "selected_interval": selected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select a contiguous interval from a basketball take."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/EgoExo"),
        help="Ego-Exo4D root containing takes.json and annotations",
    )
    parser.add_argument("--participant-uid", type=int, required=True)
    parser.add_argument("--take-uid", required=True)
    parser.add_argument("--camera", choices=("cam01", "cam02", "cam03", "cam04"), required=True)
    parser.add_argument("--detector", choices=("openpose", "vitpose"), default="openpose")
    parser.add_argument(
        "--duration-seconds",
        type=int,
        default=MIN_DURATION_SECONDS,
        choices=range(MIN_DURATION_SECONDS, MAX_DURATION_SECONDS + 1),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional YAML selection record path",
    )
    parser.add_argument(
        "--frame-manifest",
        type=Path,
        help="Optional CSV with one row per selected source frame",
    )
    args = parser.parse_args()

    takes_path = args.data_root / "takes.json"
    takes_metadata = _load_json(takes_path)
    if not isinstance(takes_metadata, list):
        raise ValueError(f"takes metadata must be a JSON list: {takes_path}")

    report = scan_take(
        data_root=args.data_root,
        takes_metadata=takes_metadata,
        participant_uid=args.participant_uid,
        take_uid=args.take_uid,
        camera=args.camera,
        detector=args.detector,
        duration_seconds=args.duration_seconds,
    )
    print(json.dumps(report, indent=2))
    if report["selected_interval"] is None:
        return 1

    if args.output:
        start, end = report["selected_interval"]
        record = {
            "participant_uid": args.participant_uid,
            "scenario": "Basketball",
            "segments": [
                {
                    "take_name": report["take_name"],
                    "take_uid": args.take_uid,
                    "camera": args.camera,
                    "start_frame": start,
                    "end_frame_exclusive": end,
                }
            ],
            "detector_2d": args.detector,
            "notes": (
                "Selected from consecutive frames with 2D/3D annotations and "
                "one detector bounding box."
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            yaml.safe_dump(record, sort_keys=False),
            encoding="utf-8",
        )
    if args.frame_manifest:
        write_frame_manifest(args.frame_manifest, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
