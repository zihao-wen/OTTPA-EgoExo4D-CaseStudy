#!/usr/bin/env python3
"""Render source video beside frozen and adapted 3D pose skeletons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


EVAL_JOINTS = (1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28)
EVAL_LINKS = (
    (1, 2),
    (1, 4),
    (4, 7),
    (2, 5),
    (5, 8),
    (1, 16),
    (16, 18),
    (18, 20),
    (2, 17),
    (17, 19),
    (19, 21),
    (16, 17),
    (16, 24),
    (17, 24),
    (24, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)
COLOR_GT = (255, 170, 40)
COLOR_BASELINE = (60, 80, 245)
COLOR_ADAPTED = (70, 210, 70)
COLOR_TEXT = (245, 245, 245)
COLOR_MUTED = (175, 180, 185)


def parse_frame_number(image_path: str) -> int:
    stem = Path(image_path).stem
    prefix, separator, value = stem.rpartition("_")
    if not separator or prefix != "frame" or not value.isdigit():
        raise ValueError(f"cannot parse source frame number from {image_path}")
    return int(value)


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"take_name", "camera", "image_path"}
    missing = required - set(rows[0] if rows else ())
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return rows


def load_metric_column(path: Path, column: str) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    if not np.isfinite(values).all() or values.size == 0:
        raise ValueError(f"{path}: invalid {column}")
    return values


def root_align(joints: np.ndarray) -> np.ndarray:
    root = joints[:, (1, 2), :].mean(axis=1, keepdims=True)
    return joints - root


def project_joints(
    joints: np.ndarray,
    origin: tuple[int, int],
    size: tuple[int, int],
    half_extent_mm: float = 1100.0,
) -> np.ndarray:
    width, height = size
    scale = min((width - 40) / (2 * half_extent_mm), (height - 50) / (2 * half_extent_mm))
    points = np.empty((joints.shape[0], 2), dtype=np.int32)
    points[:, 0] = np.rint(origin[0] + width / 2 + joints[:, 0] * scale).astype(int)
    points[:, 1] = np.rint(origin[1] + height / 2 - joints[:, 1] * scale).astype(int)
    return points


def draw_pose_panel(
    canvas: np.ndarray,
    origin: tuple[int, int],
    size: tuple[int, int],
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    title: str,
    metric_text: str,
    prediction_color: tuple[int, int, int],
) -> None:
    width, height = size
    x0, y0 = origin
    cv2.rectangle(canvas, (x0, y0), (x0 + width - 1, y0 + height - 1), (32, 36, 42), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + width - 1, y0 + height - 1), (70, 78, 88), 1)
    cv2.putText(canvas, title, (x0 + 16, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(canvas, metric_text, (x0 + 16, y0 + 53), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MUTED, 1, cv2.LINE_AA)

    pred = project_joints(root_align(prediction[None])[0, EVAL_JOINTS], origin, size)
    gt = project_joints(root_align(target[None])[0, EVAL_JOINTS], origin, size)
    joint_lookup = {joint: index for index, joint in enumerate(EVAL_JOINTS)}
    for first, second in EVAL_LINKS:
        if not (valid[first] and valid[second]):
            continue
        cv2.line(
            canvas,
            tuple(gt[joint_lookup[first]]),
            tuple(gt[joint_lookup[second]]),
            COLOR_GT,
            3,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            tuple(pred[joint_lookup[first]]),
            tuple(pred[joint_lookup[second]]),
            prediction_color,
            3,
            cv2.LINE_AA,
        )
    for index, joint in enumerate(EVAL_JOINTS):
        if not valid[joint]:
            continue
        cv2.circle(canvas, tuple(gt[index]), 3, COLOR_GT, -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pred[index]), 3, prediction_color, -1, cv2.LINE_AA)
    cv2.putText(canvas, "GT", (x0 + width - 92, y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GT, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Prediction", (x0 + width - 168, y0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, prediction_color, 1, cv2.LINE_AA)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render(
    manifest_rows: list[dict[str, str]],
    baseline_npz: Path,
    adapted_npz: Path,
    baseline_csv: Path,
    adapted_csv: Path,
    video_root: Path,
    output_path: Path,
    start_frame: int,
    end_frame: int,
    report_path: Path,
) -> dict[str, object]:
    if not 0 <= start_frame < end_frame <= len(manifest_rows):
        raise ValueError("invalid output frame range")
    with np.load(baseline_npz, allow_pickle=False) as data:
        baseline_joints = np.asarray(data["pred_joint_cam"], dtype=np.float32)
        target_joints = np.asarray(data["gt_joint_cam"], dtype=np.float32)
        valid = np.asarray(data["joint_cam_valid"], dtype=bool)
    with np.load(adapted_npz, allow_pickle=False) as data:
        adapted_joints = np.asarray(data["pred_joint_cam"], dtype=np.float32)
    baseline_mpjpe = load_metric_column(baseline_csv, "mpjpe_mm")
    adapted_mpjpe = load_metric_column(adapted_csv, "mpjpe_mm")
    baseline_pa = load_metric_column(baseline_csv, "pa_mpjpe_mm")
    adapted_pa = load_metric_column(adapted_csv, "pa_mpjpe_mm")
    expected = (len(manifest_rows), 29, 3)
    if baseline_joints.shape != expected or target_joints.shape != expected or adapted_joints.shape != expected:
        raise ValueError("joint arrays do not match the manifest stream")
    if valid.shape != expected[:2]:
        raise ValueError("valid-mask shape does not match the joint stream")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_width, output_height = 1760, 640
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (output_width, output_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {output_path}")

    by_take: dict[str, list[tuple[int, int]]] = {}
    for stream_index in range(start_frame, end_frame):
        row = manifest_rows[stream_index]
        by_take.setdefault(row["take_name"], []).append(
            (stream_index, parse_frame_number(row["image_path"]))
        )

    written = 0
    try:
        for take_name in sorted(by_take):
            camera = manifest_rows[by_take[take_name][0][0]]["camera"]
            video_path = video_root / take_name / "frame_aligned_videos" / f"{camera}.mp4"
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open source video: {video_path}")
            current_source_frame = -1
            try:
                for stream_index, source_frame in by_take[take_name]:
                    image = None
                    while current_source_frame < source_frame:
                        ok, candidate = capture.read()
                        if not ok:
                            raise RuntimeError(
                                f"source video ended at frame {current_source_frame}; "
                                f"needed {source_frame}"
                            )
                        current_source_frame += 1
                        image = candidate
                    if image is None:
                        raise RuntimeError(f"failed to read source frame {source_frame}")
                    original = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
                    canvas = np.full((output_height, output_width, 3), 18, dtype=np.uint8)
                    canvas[:540, :960] = original
                    draw_pose_panel(
                        canvas,
                        (960, 0),
                        (400, 540),
                        baseline_joints[stream_index],
                        target_joints[stream_index],
                        valid[stream_index],
                        "Frozen baseline",
                        f"MPJPE {baseline_mpjpe[stream_index]:.1f} mm",
                        COLOR_BASELINE,
                    )
                    draw_pose_panel(
                        canvas,
                        (1360, 0),
                        (400, 540),
                        adapted_joints[stream_index],
                        target_joints[stream_index],
                        valid[stream_index],
                        "OTTPA adapted",
                        f"MPJPE {adapted_mpjpe[stream_index]:.1f} mm",
                        COLOR_ADAPTED,
                    )
                    cv2.putText(
                        canvas,
                        f"UID 320 | cam03 | {take_name} | global frame {stream_index}",
                        (24, 580),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        COLOR_TEXT,
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        f"Baseline PA-MPJPE {baseline_pa[stream_index]:.1f} mm    "
                        f"Adapted PA-MPJPE {adapted_pa[stream_index]:.1f} mm",
                        (24, 614),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        COLOR_MUTED,
                        1,
                        cv2.LINE_AA,
                    )
                    progress = (stream_index - start_frame + 1) / (end_frame - start_frame)
                    cv2.rectangle(canvas, (960, 630), (1758, 636), (55, 60, 68), -1)
                    cv2.rectangle(
                        canvas,
                        (960, 630),
                        (960 + int(798 * progress), 636),
                        (70, 210, 70),
                        -1,
                    )
                    writer.write(canvas)
                    written += 1
            finally:
                capture.release()
    finally:
        writer.release()

    expected_count = end_frame - start_frame
    if written != expected_count:
        raise RuntimeError(f"wrote {written} frames; expected {expected_count}")
    report = {
        "output": str(output_path),
        "width": output_width,
        "height": output_height,
        "fps": 30.0,
        "frame_count": written,
        "duration_seconds": written / 30.0,
        "start_frame": start_frame,
        "end_frame_exclusive": end_frame,
        "sha256": sha256(output_path),
        "codec": "mp4v",
        "baseline_npz": str(baseline_npz),
        "adapted_npz": str(adapted_npz),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render source video and baseline/adapted 3D skeletons."
    )
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--baseline-npz", type=Path, required=True)
    parser.add_argument("--adapted-npz", type=Path, required=True)
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--adapted-csv", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    args = parser.parse_args()
    manifest_rows = load_manifest(args.frame_manifest)
    end_frame = len(manifest_rows) if args.end_frame is None else args.end_frame
    render(
        manifest_rows=manifest_rows,
        baseline_npz=args.baseline_npz,
        adapted_npz=args.adapted_npz,
        baseline_csv=args.baseline_csv,
        adapted_csv=args.adapted_csv,
        video_root=args.video_root,
        output_path=args.output,
        start_frame=args.start_frame,
        end_frame=end_frame,
        report_path=args.report_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
