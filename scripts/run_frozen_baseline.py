#!/usr/bin/env python3
"""Run the released pose estimator without online adaptation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(OTTPA_ROOT))
os.chdir(PROJECT_ROOT)

from check_assets import check_assets  # noqa: E402
from utils.cfg import cfg, get_args_parser, init_dirs, update_config  # noqa: E402


def checkpoint_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_plain_dict(value: Any) -> Any:
    """Convert nested config mappings into YAML-safe built-in types."""
    if isinstance(value, dict):
        return {key: to_plain_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_dict(item) for item in value]
    return value


def summarize_timing(block_seconds: list[float]) -> dict[str, float | int]:
    if not block_seconds:
        raise ValueError("at least one block timing is required")
    values = np.asarray(block_seconds, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("block timings must be finite and non-negative")
    return {
        "blocks": int(values.size),
        "mean_seconds": float(values.mean()),
        "p50_seconds": float(np.percentile(values, 50)),
        "p95_seconds": float(np.percentile(values, 95)),
        "total_seconds": float(values.sum()),
    }


def require_run_id() -> str:
    run_id = os.environ.get("OTTPA_RUN_ID", "").strip()
    if not run_id:
        raise SystemExit("OTTPA_RUN_ID must be set to a stable non-empty run ID")
    return run_id


def configure_output(run_id: str) -> Path:
    output_dir = PROJECT_ROOT / "outputs" / "runs" / run_id / "baseline"
    cfg.output_dir = str(output_dir)
    cfg.vis_dir = str(output_dir / "results")
    cfg.log_dir = str(output_dir / "log")
    cfg.checkpoint_dir = str(output_dir / "checkpoints")
    init_dirs([cfg.output_dir, cfg.vis_dir, cfg.log_dir, cfg.checkpoint_dir])
    return output_dir


def save_checkpoint_hashes(paths: tuple[str, str], destination: Path) -> None:
    report = {}
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        report[path] = checkpoint_sha256(path)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def validate_checkpoint_paths(paths: tuple[str, str]) -> None:
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"required checkpoints are missing: {missing}")


def validate_asset_tree(asset_root: Path) -> None:
    report = check_assets(asset_root)
    if not report["valid"]:
        raise FileNotFoundError(
            f"required model assets are incomplete: missing={report['missing']} "
            f"empty={report['empty']}"
        )


def main() -> int:
    args = get_args_parser()
    if not args.cfg:
        raise SystemExit("--cfg is required")
    run_id = require_run_id()
    update_config(args.cfg)
    cfg.DATASET.participant_uid = args.participant_uid
    validate_asset_tree(PROJECT_ROOT / "assets")
    checkpoint_paths = (cfg.HMR.weight_path, cfg.MNET.weight_path)
    validate_checkpoint_paths(checkpoint_paths)
    output_dir = configure_output(run_id)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from core.base import get_dataloader, prepare_network
    from core.logger import logger
    from core.utils import hmrnet_forward_batch
    from utils.cfg_human_models import cfg_hm
    from utils.eval_utils import eval_hmr

    save_checkpoint_hashes(checkpoint_paths, output_dir / "checkpoint_sha256.json")
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(to_plain_dict(cfg), sort_keys=True),
        encoding="utf-8",
    )

    logger.info(f"Run ID: {run_id}")
    logger.info("Frozen baseline: no optimizer or adaptation stage is created.")
    dataset, dataloader = get_dataloader(cfg.DATASET.test_list)
    model, _ = prepare_network(checkpoint_paths)
    model = model.cuda().eval()
    device = next(model.parameters()).device

    smpl = cfg_hm.WRAP_SMPL_MODEL
    joint_regressor = torch.from_numpy(smpl.smpl29_joint_regressor).float().cuda()
    eval_root_idx = smpl.smpl29_hips_joint_idx
    eval_joints = smpl.egoexo_eval_joints

    metric_rows: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    all_predicted = []
    all_target = []
    all_valid = []
    all_theta = []

    for block_index, (inputs, targets, meta_info) in enumerate(dataloader):
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        predicted_chunks = []
        target_chunks = []
        valid_chunks = []
        theta_chunks = []
        with torch.no_grad():
            for start in range(0, inputs["img"].shape[0], cfg.TRAIN.batch_size):
                end = min(start + cfg.TRAIN.batch_size, inputs["img"].shape[0])
                chunk_inputs = {
                    key: value[start:end].to(device, non_blocking=True)
                    if torch.is_tensor(value)
                    else value[start:end]
                    for key, value in inputs.items()
                }
                chunk_targets = {
                    key: value[start:end].to(device, non_blocking=True)
                    if torch.is_tensor(value)
                    else value[start:end]
                    for key, value in targets.items()
                }
                theta, predicted, target, _, _ = hmrnet_forward_batch(
                    inputs=chunk_inputs,
                    targets=chunk_targets,
                    model=model,
                    J_regressor=joint_regressor,
                    return_2d_proj=False,
                )
                predicted_chunks.append(predicted)
                target_chunks.append(target)
                valid_chunks.append(chunk_targets["joint_cam_valid"].cpu().numpy())
                theta_chunks.append(theta.cpu().numpy())

        predicted = np.concatenate(predicted_chunks)
        target = np.concatenate(target_chunks)
        valid = np.concatenate(valid_chunks)
        theta = np.concatenate(theta_chunks)
        if not np.isfinite(predicted).all() or not np.isfinite(target).all():
            raise FloatingPointError(f"non-finite prediction in block {block_index}")
        if not np.isfinite(valid).all() or not np.isfinite(theta).all():
            raise FloatingPointError(f"non-finite metadata in block {block_index}")

        metrics = eval_hmr(
            pred_joint_cam=predicted,
            gt_joint_cam=target,
            metrics=["mpjpe", "pa-mpjpe"],
            root_idx=eval_root_idx,
            eval_joints=eval_joints,
            valid_joints=valid,
        )
        mpjpe = np.asarray(metrics["mpjpe"], dtype=np.float64)
        pa_mpjpe = np.asarray(metrics["pa-mpjpe"], dtype=np.float64)
        if not np.isfinite(mpjpe).all() or not np.isfinite(pa_mpjpe).all():
            raise FloatingPointError(f"non-finite metric in block {block_index}")

        indices = meta_info["index"].cpu().numpy().reshape(-1)
        paths = list(meta_info["img_path"])
        for dataset_index, image_path, block_mpjpe, block_pa in zip(
            indices, paths, mpjpe, pa_mpjpe
        ):
            record = dataset.datalist[int(dataset_index)]
            metric_rows.append(
                {
                    "frame_index": int(dataset_index),
                    "source_frame_index": int(record["img_id"]),
                    "take_name": record["seq_name"],
                    "mpjpe_mm": float(block_mpjpe),
                    "pa_mpjpe_mm": float(block_pa),
                    "dataset_index": int(dataset_index),
                    "image_path": image_path,
                }
            )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
        block_rows.append(
            {
                "block_index": block_index,
                "frame_count": int(predicted.shape[0]),
                "first_frame": metric_rows[-predicted.shape[0]]["frame_index"],
                "last_frame": metric_rows[-1]["frame_index"],
                "mpjpe_mm": float(mpjpe.mean()),
                "pa_mpjpe_mm": float(pa_mpjpe.mean()),
                "seconds": elapsed,
                "peak_memory_mb": peak_memory_mb,
            }
        )
        all_predicted.append(predicted.astype(np.float32))
        all_target.append(target.astype(np.float32))
        all_valid.append(valid.astype(np.float32))
        all_theta.append(theta.astype(np.float32))
        logger.info(
            f"block={block_index} frames={predicted.shape[0]} "
            f"mpjpe={mpjpe.mean():.2f} pa={pa_mpjpe.mean():.2f} "
            f"seconds={elapsed:.3f} peak_mb={peak_memory_mb:.1f}"
        )

    if not metric_rows:
        raise RuntimeError("no frames were evaluated")
    frame_indices = [row["frame_index"] for row in metric_rows]
    if len(frame_indices) != len(set(frame_indices)):
        raise ValueError("duplicate global stream indices in baseline output")

    with (output_dir / "metrics_per_frame.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "frame_index",
                "source_frame_index",
                "take_name",
                "mpjpe_mm",
                "pa_mpjpe_mm",
                "dataset_index",
                "image_path",
            ),
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    with (output_dir / "blocks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(block_rows[0]))
        writer.writeheader()
        writer.writerows(block_rows)

    np.savez_compressed(
        output_dir / "predictions.npz",
        pred_joint_cam=np.concatenate(all_predicted),
        gt_joint_cam=np.concatenate(all_target),
        joint_cam_valid=np.concatenate(all_valid),
        smpl_theta=np.concatenate(all_theta),
        stream_frame_index=np.asarray(frame_indices, dtype=np.int64),
        source_frame_index=np.asarray(
            [row["source_frame_index"] for row in metric_rows],
            dtype=np.int64,
        ),
    )

    summary = {
        "run_id": run_id,
        "mode": "frozen_pretrained",
        "frame_count": len(metric_rows),
        "first_frame": frame_indices[0],
        "last_frame": frame_indices[-1],
        "mpjpe_mm": float(np.mean([row["mpjpe_mm"] for row in metric_rows])),
        "pa_mpjpe_mm": float(np.mean([row["pa_mpjpe_mm"] for row in metric_rows])),
        "timing": summarize_timing([row["seconds"] for row in block_rows]),
        "peak_memory_mb": float(max(row["peak_memory_mb"] for row in block_rows)),
        "checkpoint_hashes": json.loads(
            (output_dir / "checkpoint_sha256.json").read_text(encoding="utf-8")
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(f"Summary: {json.dumps(summary, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
