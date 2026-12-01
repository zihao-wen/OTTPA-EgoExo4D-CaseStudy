#!/usr/bin/env python3
"""Compute per-frame 17-joint MPJPE and PA-MPJPE in millimeters."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_JOINTS = 17
DEFAULT_ROOT_INDICES = (0, 1)


def _as_float_array(values: np.ndarray, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def root_align(
    joints: np.ndarray,
    root_indices: tuple[int, int] = DEFAULT_ROOT_INDICES,
) -> np.ndarray:
    """Subtract the mean root position from every frame."""
    root = np.mean(joints[:, root_indices, :], axis=1, keepdims=True)
    return joints - root


def similarity_align(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply the least-squares similarity transform from prediction to target."""
    predicted_centroid = predicted.mean(axis=0)
    target_centroid = target.mean(axis=0)
    centered_predicted = predicted - predicted_centroid
    centered_target = target - target_centroid

    covariance = centered_predicted.T @ centered_target
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        singular_values[-1] *= -1
        rotation = vt.T @ u.T

    predicted_variance = np.sum(centered_predicted**2)
    if predicted_variance <= np.finfo(np.float64).eps:
        raise ValueError("cannot align a frame with zero prediction variance")
    scale = np.sum(singular_values) / predicted_variance
    translation = target_centroid - scale * (rotation @ predicted_centroid)
    return scale * (predicted @ rotation.T) + translation


def evaluate_tracking(
    predicted: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray | None = None,
    root_indices: tuple[int, int] = DEFAULT_ROOT_INDICES,
) -> dict[str, Any]:
    """Evaluate aligned camera-space joints for an identical frame sequence."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.ndim != 3 or predicted.shape[1:] != (EXPECTED_JOINTS, 3):
        raise ValueError(
            f"predicted must have shape (T, {EXPECTED_JOINTS}, 3); "
            f"got {predicted.shape}"
        )
    if target.shape != predicted.shape:
        raise ValueError(
            f"target shape {target.shape} must match predicted shape {predicted.shape}"
        )
    frame_count = predicted.shape[0]
    predicted = _as_float_array(predicted, "predicted", predicted.shape)
    target = _as_float_array(target, "target", target.shape)

    if valid is None:
        valid_array = np.ones((frame_count, EXPECTED_JOINTS), dtype=bool)
    else:
        valid_array = np.asarray(valid)
        if valid_array.shape != (frame_count, EXPECTED_JOINTS):
            raise ValueError(
                f"valid must have shape ({frame_count}, {EXPECTED_JOINTS}); "
                f"got {valid_array.shape}"
            )
        valid_array = valid_array.astype(bool)

    predicted_root = root_align(predicted, root_indices)
    target_root = root_align(target, root_indices)
    mpjpe = np.full(frame_count, np.nan, dtype=np.float64)
    pa_mpjpe = np.full(frame_count, np.nan, dtype=np.float64)

    for frame in range(frame_count):
        frame_valid = valid_array[frame]
        valid_count = int(frame_valid.sum())
        if valid_count == 0:
            continue
        predicted_joints = predicted_root[frame, frame_valid]
        target_joints = target_root[frame, frame_valid]
        mpjpe[frame] = np.linalg.norm(
            predicted_joints - target_joints, axis=1
        ).mean()
        if valid_count >= 3:
            aligned = similarity_align(predicted_joints, target_joints)
            pa_mpjpe[frame] = np.linalg.norm(aligned - target_joints, axis=1).mean()

    valid_frames = np.isfinite(mpjpe)
    return {
        "frame_count": frame_count,
        "evaluated_frames": int(valid_frames.sum()),
        "mpjpe_mm": mpjpe,
        "pa_mpjpe_mm": pa_mpjpe,
        "mean_mpjpe_mm": float(np.nanmean(mpjpe)) if valid_frames.any() else None,
        "mean_pa_mpjpe_mm": (
            float(np.nanmean(pa_mpjpe)) if np.isfinite(pa_mpjpe).any() else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate 17-joint tracking errors from an NPZ file."
    )
    parser.add_argument("npz", type=Path, help="NPZ file with predictions and targets")
    parser.add_argument("--pred-key", default="pred_joint_cam")
    parser.add_argument("--target-key", default="gt_joint_cam")
    parser.add_argument("--valid-key", default="joint_cam_valid")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()

    with np.load(args.npz) as data:
        for key in (args.pred_key, args.target_key):
            if key not in data:
                raise KeyError(f"NPZ key {key!r} is missing")
        valid = data[args.valid_key] if args.valid_key in data else None
        result = evaluate_tracking(data[args.pred_key], data[args.target_key], valid)

    summary = {
        "frame_count": result["frame_count"],
        "evaluated_frames": result["evaluated_frames"],
        "mean_mpjpe_mm": result["mean_mpjpe_mm"],
        "mean_pa_mpjpe_mm": result["mean_pa_mpjpe_mm"],
    }
    print(json.dumps(summary, indent=2))

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("frame_index", "mpjpe_mm", "pa_mpjpe_mm"))
            for frame, (mpjpe, pa_mpjpe) in enumerate(
                zip(result["mpjpe_mm"], result["pa_mpjpe_mm"])
            ):
                writer.writerow((frame, mpjpe, pa_mpjpe))

    return 0 if result["evaluated_frames"] == result["frame_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
