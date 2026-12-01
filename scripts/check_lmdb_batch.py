#!/usr/bin/env python3
"""Load one real streaming batch from the selected EgoExo LMDB."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(OTTPA_ROOT))
os.chdir(PROJECT_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one LMDB-backed batch.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    from utils.cfg import cfg, update_config

    update_config(str(args.config))
    cfg.DATASET.workers = 0
    import torch
    from core.base import get_dataloader

    dataset, dataloader = get_dataloader(cfg.DATASET.test_list)
    inputs, targets, meta_info = next(iter(dataloader))
    checks = {
        "dataset_samples": len(dataset),
        "sequences": len(dataset.seq_names),
        "image": list(inputs["img"].shape),
        "joint_2d": list(inputs["joint_img"].shape),
        "joint_2d_valid": list(inputs["joint_img_valid"].shape),
        "joint_3d": list(targets["joint_cam"].shape),
        "joint_3d_valid": list(targets["joint_cam_valid"].shape),
        "index": list(meta_info["index"].shape),
        "finite": True,
        "valid": False,
    }
    for group in (inputs, targets):
        for value in group.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                checks["finite"] = False
    expected_prefix = (min(160, len(dataset)), 3, 224, 224)
    checks["valid"] = checks["image"] == list(expected_prefix) and checks["finite"]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    return 0 if checks["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
