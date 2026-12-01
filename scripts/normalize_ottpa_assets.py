#!/usr/bin/env python3
"""Place OTTPA asset downloads into the expected project layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


TARGET_BY_NAME = {
    "J_regressor_h36m_smpl.npy": Path("human_models/J_regressor_h36m_smpl.npy"),
    "smpl_mean_params.npz": Path("human_models/smpl_mean_params.npz"),
    "gmm_08.pkl": Path("pose_prior/gmm_08.pkl"),
    "hmr_basemodel.pt": Path("pretrained_models/hmr_basemodel.pt"),
    "motionnet.pth": Path("pretrained_models/motionnet.pth"),
    "mean.pt": Path("pretrained_models/motionnet_stats/mean.pt"),
    "std.pt": Path("pretrained_models/motionnet_stats/std.pt"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_assets(source_root: Path) -> dict[str, list[Path]]:
    """Index required filenames recursively, rejecting ambiguous matches."""
    matches = {name: [] for name in TARGET_BY_NAME}
    for path in source_root.rglob("*"):
        if path.is_file() and path.name in matches:
            matches[path.name].append(path)

    ambiguous = {
        name: paths for name, paths in matches.items() if len(paths) > 1
    }
    if ambiguous:
        formatted = "; ".join(
            f"{name}: {[str(path) for path in paths]}"
            for name, paths in sorted(ambiguous.items())
        )
        raise ValueError(f"ambiguous asset filenames: {formatted}")
    return matches


def normalize_ottpa_assets(source_root: Path, asset_root: Path) -> dict:
    matches = discover_assets(source_root)
    missing = [name for name, paths in matches.items() if not paths]
    if missing:
        raise FileNotFoundError(f"missing required assets: {sorted(missing)}")

    copied = []
    for name, target_relative in TARGET_BY_NAME.items():
        source = matches[name][0]
        target = asset_root / target_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(
            {
                "source": str(source),
                "target": str(target),
                "size_bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        )
    return {"valid": True, "files": copied}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy OTTPA downloads into the expected assets layout."
    )
    parser.add_argument("source_root", type=Path)
    parser.add_argument("--asset-root", type=Path, default=Path("assets"))
    args = parser.parse_args()
    report = normalize_ottpa_assets(args.source_root, args.asset_root)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
