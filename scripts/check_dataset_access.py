#!/usr/bin/env python3
"""Check local Ego-Exo4D inputs without downloading or modifying dataset files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


REQUIRED_PATHS = (
    ("takes.json", "json"),
    ("annotations/ego_pose/train/body/automatic", "directory"),
    ("annotations/ego_pose/train/camera_pose", "directory"),
    ("annotations/ego_pose/val/body/automatic", "directory"),
    ("annotations/ego_pose/val/camera_pose", "directory"),
)


def check_dataset(root: Path, detector: str) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    missing: list[str] = []
    empty: list[str] = []
    split_coverage = {
        "train": {"body": False, "camera": False},
        "val": {"body": False, "camera": False},
    }
    for relative_path, kind in REQUIRED_PATHS:
        path = root / relative_path
        exists = path.is_file() if kind == "json" else path.is_dir()
        nonempty = False
        if exists and kind == "json":
            nonempty = path.stat().st_size > 0
            if nonempty:
                try:
                    metadata = json.loads(path.read_text(encoding="utf-8"))
                    nonempty = isinstance(metadata, list) and bool(metadata)
                except (OSError, json.JSONDecodeError):
                    nonempty = False
        elif exists:
            nonempty = any(path.iterdir())
        if relative_path.startswith("annotations/ego_pose/"):
            split = relative_path.split("/")[2]
            component = "body" if "/body/" in relative_path else "camera"
            if nonempty:
                split_coverage[split][component] = True
        if not exists:
            missing.append(relative_path)
        elif not nonempty:
            empty.append(relative_path)
        entries.append(
            {
                "path": relative_path,
                "exists": exists,
                "nonempty": nonempty,
            }
        )

    misc_detection = root / "misc" / detector
    misc_valid_list = root / "misc" / "washed_trainval.txt"
    empty_required = []
    for path in (misc_detection, misc_valid_list):
        exists = path.exists()
        nonempty = (
            path.is_dir() and any(path.iterdir())
            if path.is_dir()
            else path.is_file() and path.stat().st_size > 0
        )
        if not exists:
            missing.append(str(path.relative_to(root)))
        elif not nonempty:
            empty.append(str(path.relative_to(root)))
            empty_required.append(str(path.relative_to(root)))
        entries.append(
            {
                "path": str(path),
                "exists": exists,
                "nonempty": nonempty,
            }
        )

    credential_variables = (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
    )
    configured_credentials = [
        name for name in credential_variables if os.environ.get(name)
    ]
    aws_credentials_file = Path.home() / ".aws" / "credentials"
    if aws_credentials_file.is_file():
        configured_credentials.append(str(aws_credentials_file))

    splits_with_files = [
        split
        for split, coverage in split_coverage.items()
        if coverage["body"] and coverage["camera"]
    ]
    return {
        "valid": not missing and not empty_required and bool(splits_with_files),
        "dataset_root": str(root),
        "detector": detector,
        "required_paths": entries,
        "missing": missing,
        "empty": empty,
        "empty_required": empty_required,
        "splits_with_files": splits_with_files,
        "credential_sources_present": configured_credentials,
        "full_dataset_download_required": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check selected Ego-Exo4D inputs and access surfaces."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/EgoExo"),
        help="Ego-Exo4D root containing takes.json and annotations",
    )
    parser.add_argument(
        "--detector",
        choices=("openpose", "vitpose"),
        default="openpose",
        help="Precomputed 2D detector directory to check",
    )
    args = parser.parse_args()

    report = check_dataset(args.data_root, args.detector)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
