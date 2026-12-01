#!/usr/bin/env python3
"""Reconstruct adapted joints from released per-frame SMPL parameters."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(OTTPA_ROOT))

from export_adapted_metrics import load_frame_manifest  # noqa: E402


def load_adapted_theta(
    result_dir: Path,
    manifest: dict[str, int],
    frame_count: int,
) -> np.ndarray:
    theta = np.full((frame_count, 85), np.nan, dtype=np.float32)
    for result_path in sorted(result_dir.glob("*.npz")):
        with np.load(result_path, allow_pickle=False) as data:
            required = ("framewise_hmr_smpl", "framewise_path")
            missing = [key for key in required if key not in data]
            if missing:
                raise KeyError(f"{result_path} is missing keys: {missing}")
            values = np.asarray(data["framewise_hmr_smpl"], dtype=np.float32)
            paths = np.asarray(data["framewise_path"], dtype=str)
        if values.ndim != 2 or values.shape[1] != 85:
            raise ValueError(f"{result_path}: unexpected theta shape {values.shape}")
        if values.shape[0] != paths.shape[0]:
            raise ValueError(f"{result_path}: theta/path length mismatch")
        for frame_path, parameters in zip(paths, values):
            parts = Path(str(frame_path)).parts
            if len(parts) < 3:
                raise ValueError(f"cannot map adapted frame path: {frame_path}")
            key = "/".join(parts[-3:])
            if key not in manifest:
                raise ValueError(f"adapted frame is absent from manifest: {key}")
            index = manifest[key]
            if not np.isnan(theta[index, 0]):
                raise ValueError(f"duplicate adapted frame: {key}")
            theta[index] = parameters
    missing = np.where(np.isnan(theta[:, 0]))[0]
    if missing.size:
        raise ValueError(
            f"adapted theta misses {missing.size} frames; first={int(missing[0])}"
        )
    if not np.isfinite(theta).all():
        raise FloatingPointError("adapted theta contains non-finite values")
    return theta


def reconstruct_joints(theta: np.ndarray) -> np.ndarray:
    import torch
    from utils.cfg_human_models import cfg_hm
    from utils.geometry import axis_angle_to_matrix

    smpl = cfg_hm.WRAP_SMPL_MODEL
    layer = smpl.layer["neutral"].cuda().eval()
    regressor = torch.from_numpy(smpl.smpl29_joint_regressor).float().cuda()
    root_index = smpl.smpl29_root_joint_idx
    output = np.empty((theta.shape[0], 29, 3), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, theta.shape[0], 256):
            end = min(start + 256, theta.shape[0])
            batch = torch.from_numpy(theta[start:end]).float().cuda()
            pose = axis_angle_to_matrix(batch[:, :72].reshape(-1, 24, 3))
            vertices = layer(
                betas=batch[:, 72:82],
                body_pose=pose[:, 1:],
                global_orient=pose[:, 0:1],
            ).vertices
            camera_vertices = vertices + batch[:, None, 82:85]
            joints = torch.matmul(regressor[None, :, :], camera_vertices * 1000.0)
            joints = joints - joints[:, root_index : root_index + 1, :]
            output[start:end] = joints.cpu().numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("reconstructed adapted joints are non-finite")
    return output


def read_metrics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no metric rows")
    frames = np.asarray([int(row["frame_index"]) for row in rows])
    if not np.array_equal(frames, np.arange(len(rows))):
        raise ValueError(f"{path}: frame indices are not the complete global stream")
    return (
        np.asarray([float(row["mpjpe_mm"]) for row in rows], dtype=np.float64),
        np.asarray([float(row["pa_mpjpe_mm"]) for row in rows], dtype=np.float64),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export adapted camera-space joints for comparison rendering."
    )
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--baseline-npz", type=Path, required=True)
    parser.add_argument("--adapted-csv", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch
    from utils.cfg_human_models import cfg_hm
    from utils.eval_utils import eval_hmr

    with np.load(args.baseline_npz, allow_pickle=False) as data:
        gt_joints = np.asarray(data["gt_joint_cam"], dtype=np.float32)
        valid = np.asarray(data["joint_cam_valid"], dtype=np.float32)
        stream_frames = np.asarray(data["stream_frame_index"], dtype=np.int64)
    frame_count = gt_joints.shape[0]
    if stream_frames.shape != (frame_count,) or not np.array_equal(
        stream_frames, np.arange(frame_count)
    ):
        raise ValueError("baseline stream frame indices must be contiguous")

    manifest = load_frame_manifest(args.frame_manifest)
    if len(manifest) != frame_count:
        raise ValueError(
            f"manifest has {len(manifest)} frames, baseline has {frame_count}"
        )
    theta = load_adapted_theta(args.result_dir, manifest, frame_count)
    adapted_joints = reconstruct_joints(theta)

    smpl = cfg_hm.WRAP_SMPL_MODEL
    metrics = eval_hmr(
        pred_joint_cam=adapted_joints,
        gt_joint_cam=gt_joints,
        metrics=["mpjpe", "pa-mpjpe"],
        root_idx=smpl.smpl29_hips_joint_idx,
        eval_joints=smpl.egoexo_eval_joints,
        valid_joints=valid,
    )
    expected_mpjpe, expected_pa = read_metrics(args.adapted_csv)
    mpjpe = np.asarray(metrics["mpjpe"], dtype=np.float64)
    pa_mpjpe = np.asarray(metrics["pa-mpjpe"], dtype=np.float64)
    mpjpe_error = float(np.max(np.abs(mpjpe - expected_mpjpe)))
    pa_error = float(np.max(np.abs(pa_mpjpe - expected_pa)))
    if mpjpe_error > 0.1 or pa_error > 0.1:
        raise ValueError(
            f"reconstructed metrics disagree with adapted CSV: "
            f"mpjpe={mpjpe_error}, pa={pa_error}"
        )

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_npz,
        pred_joint_cam=adapted_joints,
        gt_joint_cam=gt_joints,
        joint_cam_valid=valid,
        smpl_theta=theta,
        stream_frame_index=stream_frames,
        reconstructed_mpjpe_mm=mpjpe.astype(np.float32),
        reconstructed_pa_mpjpe_mm=pa_mpjpe.astype(np.float32),
    )
    report = {
        "frame_count": frame_count,
        "joint_count": int(adapted_joints.shape[1]),
        "max_abs_mpjpe_mm_vs_adapted_csv": mpjpe_error,
        "max_abs_pa_mpjpe_mm_vs_adapted_csv": pa_error,
        "finite": True,
        "source_results": str(args.result_dir),
        "frame_manifest": str(args.frame_manifest),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
