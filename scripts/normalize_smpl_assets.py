#!/usr/bin/env python3
"""Copy licensed SMPL model files into the filenames expected by OTTPA."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import shutil
from pathlib import Path

import numpy as np


TARGET_BY_GENDER = {
    "f": "SMPL_FEMALE.pkl",
    "m": "SMPL_MALE.pkl",
    "neutral": "SMPL_NEUTRAL.pkl",
}
SOURCE_PATTERN = re.compile(
    r"^basicmodel_(f|m|neutral)_lbs_10_207_0_v(1\.0\.0|1\.1\.0)\.pkl$",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_smpl_pickle(path: Path) -> None:
    """Check the basic SMPL topology arrays without requiring chumpy."""
    with path.open("rb") as handle:
        data = pickle.load(handle, encoding="latin-1")
    missing = {
        "v_template",
        "shapedirs",
        "posedirs",
        "J_regressor",
        "weights",
        "f",
    } - set(data)
    if missing:
        raise ValueError(f"{path} is missing SMPL keys: {sorted(missing)}")
    if np.asarray(data["v_template"]).shape != (6890, 3):
        raise ValueError(f"{path} has an unexpected vertex template shape")
    if np.asarray(data["f"]).shape != (13776, 3):
        raise ValueError(f"{path} has an unexpected face topology shape")


def normalize_smpl_assets(source_dir: Path, target_dir: Path) -> dict:
    matches: dict[str, list[Path]] = {
        gender: [] for gender in TARGET_BY_GENDER
    }
    for path in source_dir.rglob("*"):
        match = SOURCE_PATTERN.fullmatch(path.name)
        if path.is_file() and match is not None:
            matches[match.group(1).lower()].append(path)
    ambiguous = {gender: paths for gender, paths in matches.items() if len(paths) > 1}
    if ambiguous:
        raise ValueError(f"ambiguous SMPL source files: {ambiguous}")
    missing = [name for name, paths in matches.items() if not paths]
    if missing:
        raise FileNotFoundError(f"missing SMPL source files: {sorted(missing)}")

    files = []
    for gender, target_name in TARGET_BY_GENDER.items():
        source = matches[gender][0]
        validate_smpl_pickle(source)
        target = target_dir / target_name
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append(
            {
                "source": str(source),
                "target": str(target),
                "size_bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        )
    return {"valid": True, "files": files}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy official SMPL files to OTTPA's expected names."
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="Directory containing basicModel_*_lbs_*_v1.0.0.pkl",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("assets/human_models/smpl"),
    )
    args = parser.parse_args()
    report = normalize_smpl_assets(args.source_dir, args.target_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
