#!/usr/bin/env python3
"""Validate the selected Ego-Exo4D stream with the released loader."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(OTTPA_ROOT))
os.chdir(PROJECT_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate selected Ego-Exo4D annotations through the OTTPA loader."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    from dataset.EgoExo.dataset import EgoExo
    from utils.cfg import cfg, update_config

    update_config(str(args.config))
    dataset = EgoExo(transform=None, load_data=True)
    if not dataset.datalist:
        raise RuntimeError("selected loader output is empty")
    if len(dataset.seq_names) != len(cfg.DATASET.take_uids):
        raise ValueError(
            f"expected {len(cfg.DATASET.take_uids)} sequences; "
            f"got {len(dataset.seq_names)}"
        )

    metadata = {
        entry["take_name"]: entry
        for entry in json.loads(
            (PROJECT_ROOT / "data/EgoExo/takes.json").read_text(encoding="utf-8")
        )
    }
    camera = cfg.DATASET.cam_keys[0]
    rows = []
    summaries = []
    for sequence_name, (start, end) in dataset.seq_start_end_idx.items():
        sequence_rows = dataset.datalist[start:end]
        joint_cam = np.stack([row["joint_cam"] for row in sequence_rows])
        valid = np.stack([row["joint_cam_valid"] for row in sequence_rows])
        if joint_cam.shape[1:] != (19, 3):
            raise ValueError(f"unexpected joint shape for {sequence_name}: {joint_cam.shape}")
        if not np.isfinite(joint_cam).all() or not np.isfinite(valid).all():
            raise FloatingPointError(f"non-finite annotation in {sequence_name}")

        take_name = sequence_name.removesuffix(f"_{camera}")
        take = metadata[take_name]
        configured_start, configured_end = cfg.DATASET.take_intervals[take["take_uid"]]
        frame_indices = [int(row["img_id"]) for row in sequence_rows]
        if len(frame_indices) != len(set(frame_indices)):
            raise ValueError(f"duplicate source frames in {sequence_name}")
        if min(frame_indices) < configured_start or max(frame_indices) >= configured_end:
            raise ValueError(f"frames outside configured interval in {sequence_name}")

        for row in sequence_rows:
            rows.append(
                {
                    "take_uid": take["take_uid"],
                    "take_name": take_name,
                    "camera": camera,
                    "configured_start_frame": configured_start,
                    "configured_end_frame_exclusive": configured_end,
                    "frame_index": int(row["img_id"]),
                    "image_path": row["img_path"],
                    "valid_joint_count": int(row["joint_cam_valid"].sum()),
                }
            )
        summaries.append(
            {
                "sequence": sequence_name,
                "take_uid": take["take_uid"],
                "samples": len(sequence_rows),
                "first_frame": min(frame_indices),
                "last_frame": max(frame_indices),
                "complete_160_frame_blocks": len(sequence_rows) // 160,
                "mean_valid_joints": float(valid.sum(axis=1).mean()),
            }
        )

    all_frame_keys = [
        (row["take_uid"], row["frame_index"]) for row in rows
    ]
    if len(all_frame_keys) != len(set(all_frame_keys)):
        raise ValueError("duplicate take/frame keys in loader output")

    args.frame_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.frame_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "valid": True,
        "participant_uid": cfg.DATASET.participant_uid,
        "camera": camera,
        "detector_2d": cfg.DATASET.detection_2d,
        "samples": len(rows),
        "sequences": summaries,
        "valid_joint_count_distribution": dict(
            sorted(Counter(row["valid_joint_count"] for row in rows).items())
        ),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
