#!/usr/bin/env python3
"""Assemble the selected Ego-Exo4D stream without copying large files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def _link_or_verify(link: Path, target: Path) -> None:
    target = target.resolve()
    if link.is_symlink():
        if link.resolve() != target:
            raise ValueError(f"existing symlink points elsewhere: {link}")
        return
    if link.exists():
        raise ValueError(f"refusing to replace existing path: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=target.is_dir())


def _directory(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise ValueError(f"expected directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _link_file_or_verify(link: Path, target: Path) -> None:
    if link.is_file() and not link.is_symlink():
        if link.read_bytes() != target.read_bytes():
            raise ValueError(f"existing file differs from source: {link}")
        return
    _link_or_verify(link, target)


def stage_selected_data(
    official_root: Path,
    misc_root: Path,
    data_root: Path,
    uids: Iterable[str],
) -> dict:
    uid_list = list(dict.fromkeys(uids))
    if not uid_list:
        raise ValueError("at least one take UID is required")
    metadata = json.loads((official_root / "takes.json").read_text(encoding="utf-8"))
    by_uid = {entry["take_uid"]: entry for entry in metadata}
    missing = [uid for uid in uid_list if uid not in by_uid]
    if missing:
        raise ValueError(f"selected UIDs are absent from takes.json: {missing}")

    data_root.mkdir(parents=True, exist_ok=True)
    selected_metadata = [by_uid[uid] for uid in uid_list]
    takes_json = data_root / "takes.json"
    expected_metadata = json.dumps(selected_metadata, indent=2) + "\n"
    if takes_json.exists():
        if takes_json.read_text(encoding="utf-8") != expected_metadata:
            raise ValueError(f"existing takes.json differs: {takes_json}")
    else:
        takes_json.write_text(expected_metadata, encoding="utf-8")

    train = official_root / "annotations" / "ego_pose" / "train"
    _link_or_verify(
        data_root / "annotations/ego_pose/train/body/automatic",
        train / "body" / "automatic",
    )
    _link_or_verify(
        data_root / "annotations/ego_pose/train/camera_pose",
        train / "camera_pose",
    )
    _directory(data_root / "annotations/ego_pose/val/body/automatic")
    _directory(data_root / "annotations/ego_pose/val/camera_pose")

    _link_or_verify(data_root / "takes", official_root / "takes")
    _link_file_or_verify(
        data_root / "misc/washed_trainval.txt",
        misc_root / "washed_trainval.txt",
    )
    _link_or_verify(data_root / "misc/openpose", misc_root / "openpose")

    return {
        "data_root": str(data_root),
        "take_count": len(uid_list),
        "take_uids": uid_list,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage selected Ego-Exo4D files into OTTPA's data layout."
    )
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--misc-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--uids", nargs="+", required=True)
    args = parser.parse_args()
    report = stage_selected_data(
        args.official_root,
        args.misc_root,
        args.data_root,
        args.uids,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
