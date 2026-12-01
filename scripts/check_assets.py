#!/usr/bin/env python3
"""Check that licensed OTTPA model assets are present and non-empty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


REQUIRED_ASSETS = (
    "human_models/J_regressor_h36m_smpl.npy",
    "human_models/smpl_mean_params.npz",
    "human_models/smpl/SMPL_FEMALE.pkl",
    "human_models/smpl/SMPL_MALE.pkl",
    "human_models/smpl/SMPL_NEUTRAL.pkl",
    "pose_prior/gmm_08.pkl",
    "pretrained_models/hmr_basemodel.pt",
    "pretrained_models/motionnet.pth",
    "pretrained_models/motionnet_stats/mean.pt",
    "pretrained_models/motionnet_stats/std.pt",
)


def check_assets(asset_root: Path) -> dict[str, object]:
    files: list[dict[str, object]] = []
    missing: list[str] = []
    empty: list[str] = []

    for relative_path in REQUIRED_ASSETS:
        path = asset_root / relative_path
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        status = "ok"
        if not exists:
            status = "missing"
            missing.append(relative_path)
        elif size == 0:
            status = "empty"
            empty.append(relative_path)
        files.append(
            {
                "path": relative_path,
                "status": status,
                "size_bytes": size,
            }
        )

    return {
        "valid": not missing and not empty,
        "asset_root": str(asset_root),
        "required_count": len(REQUIRED_ASSETS),
        "missing": missing,
        "empty": empty,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check required OTTPA assets.")
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=Path("assets"),
        help="Directory containing human_models, pose_prior, and pretrained_models",
    )
    args = parser.parse_args()

    report = check_assets(args.asset_root)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
