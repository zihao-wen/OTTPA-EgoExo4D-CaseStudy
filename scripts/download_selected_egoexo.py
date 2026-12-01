#!/usr/bin/env python3
"""Download only selected take videos for one camera and their pseudo-GT."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any


def read_manifest(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        lines = (line for line in handle if not line.startswith("#"))
        return list(csv.DictReader(lines))


def select_files(
    rows: list[dict[str, str]],
    uids: list[str],
    camera: str,
) -> list[dict[str, str]]:
    """Select one pseudo-GT JSON and one camera video per requested take."""
    if not uids or len(uids) != len(set(uids)):
        raise ValueError("uids must be a non-empty list without duplicates")
    selected = []
    for uid in uids:
        pseudo = [
            row
            for row in rows
            if row["part"] == "ego_pose_pseudo_gt"
            and row["uid"] == uid
            and row["path"].endswith(f"/body/automatic/{uid}.json")
        ]
        video = [
            row
            for row in rows
            if row["part"] == "takes"
            and row["uid"] == uid
            and row["path"].endswith(f"/frame_aligned_videos/{camera}.mp4")
        ]
        if len(pseudo) != 1:
            raise ValueError(f"expected one pseudo-GT row for {uid}; got {len(pseudo)}")
        if len(video) != 1:
            raise ValueError(f"expected one {camera} video row for {uid}; got {len(video)}")
        selected.extend((pseudo[0], video[0]))
    return selected


def destination_path(output_root: Path, relative_path: str) -> Path:
    """Resolve a manifest path while preventing traversal outside output_root."""
    root = output_root.resolve()
    destination = (root / relative_path).resolve()
    if destination != root and root not in destination.parents:
        raise ValueError(f"manifest path escapes output root: {relative_path}")
    return destination


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def existing_matches(row: dict[str, str], path: Path) -> bool:
    if not path.is_file() or path.stat().st_size != int(row["size"]):
        return False
    return not row["md5"] or md5_file(path) == row["md5"]


def download_rows(rows: list[dict[str, str]], output_root: Path) -> list[dict[str, Any]]:
    """Fetch selected rows through the official Lab22 API."""
    from lab22.api import PlatformClient, api_key_from_env
    from lab22.download import fetch_into_memory
    from lab22.manifest import ManifestFile

    client = PlatformClient(api_key_from_env(), uuid.uuid4().hex)
    output_root.mkdir(parents=True, exist_ok=True)
    report = []
    for row in sorted(rows, key=lambda item: (item["part"], item["path"])):
        destination = destination_path(output_root, row["path"])
        if existing_matches(row, destination):
            status = "already_present"
        else:
            if destination.exists():
                raise ValueError(f"existing file does not match manifest: {destination}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = fetch_into_memory(
                client,
                "egoexo4d",
                ManifestFile.from_row(row),
            )
            temporary = destination.with_name(
                f".{destination.name}.{uuid.uuid4().hex}.part"
            )
            try:
                temporary.write_bytes(data)
                if not existing_matches(row, temporary):
                    raise ValueError(f"downloaded file failed verification: {destination}")
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
            status = "downloaded"
        report.append(
            {
                "path": row["path"],
                "part": row["part"],
                "uid": row["uid"],
                "size": int(row["size"]),
                "md5": row["md5"],
                "status": status,
            }
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download selected Ego-Exo4D pseudo-GT and one camera per take."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--camera", default="cam03")
    parser.add_argument("--uids", nargs="+", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = select_files(read_manifest(args.manifest), args.uids, args.camera)
    summary = {
        "file_count": len(rows),
        "size_bytes": sum(int(row["size"]) for row in rows),
        "files": [
            {
                "part": row["part"],
                "path": row["path"],
                "size": int(row["size"]),
                "md5": row["md5"],
            }
            for row in rows
        ],
    }
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return 0

    report = download_rows(rows, args.output_root)
    report_path = args.output_root / "selected_download_manifest.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"downloaded": report, "manifest": str(report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
