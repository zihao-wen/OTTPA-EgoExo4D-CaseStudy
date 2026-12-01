#!/usr/bin/env python3
"""List basketball takes and available exocentric cameras from Ego-Exo4D metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_PARTICIPANTS = (320, 316)
DEFAULT_CAMERAS = ("cam01", "cam02", "cam03", "cam04")


def list_basketball_takes(
    metadata: Any,
    participant_uids: tuple[int, ...],
    camera_keys: tuple[str, ...] = DEFAULT_CAMERAS,
) -> list[dict[str, Any]]:
    """Return metadata entries for the requested basketball participants."""
    if not isinstance(metadata, list):
        raise ValueError("takes metadata must be a JSON list")

    requested = set(participant_uids)
    selected: list[dict[str, Any]] = []
    for take in metadata:
        if not isinstance(take, dict):
            continue
        if take.get("participant_uid") not in requested:
            continue
        if take.get("parent_task_name") != "Basketball":
            continue

        videos = take.get("frame_aligned_videos", {})
        cameras = [
            camera
            for camera in camera_keys
            if isinstance(videos, dict) and camera in videos
        ]
        selected.append(
            {
                "participant_uid": take.get("participant_uid"),
                "take_uid": take.get("take_uid"),
                "take_name": take.get("take_name"),
                "root_dir": take.get("root_dir"),
                "cameras": cameras,
            }
        )

    return sorted(
        selected,
        key=lambda item: (
            item["participant_uid"],
            item["take_name"] or "",
            item["take_uid"] or "",
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="List candidate basketball takes without reading source videos."
    )
    parser.add_argument("takes_json", type=Path, help="Path to takes.json")
    parser.add_argument(
        "--participant-uid",
        type=int,
        action="append",
        dest="participant_uids",
        help="Participant UID to include; defaults to 320 and 316",
    )
    args = parser.parse_args()

    participant_uids = tuple(args.participant_uids or DEFAULT_PARTICIPANTS)
    with args.takes_json.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    takes = list_basketball_takes(metadata, participant_uids)

    print(json.dumps({"participant_uids": participant_uids, "takes": takes}, indent=2))
    return 0 if takes else 1


if __name__ == "__main__":
    raise SystemExit(main())
