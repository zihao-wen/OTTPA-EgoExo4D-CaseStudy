#!/usr/bin/env python3
"""Build an OTTPA config for one validated Ego-Exo4D source interval."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from validate_selection import load_selection_record, validate_selection_record


def build_config(base_config: dict, selection: dict) -> dict:
    """Return a copied config restricted to the selected source interval."""
    errors, _ = validate_selection_record(selection)
    if errors:
        raise ValueError("invalid selection record: " + "; ".join(errors))

    dataset = base_config.get("DATASET")
    if not isinstance(dataset, dict):
        raise ValueError("base config must contain a DATASET mapping")
    segments = selection["segments"]
    cameras = {segment["camera"] for segment in segments}
    if len(cameras) != 1:
        raise ValueError("all selected segments must use one camera")
    take_uids = [segment["take_uid"] for segment in segments]
    if len(take_uids) != len(set(take_uids)):
        raise ValueError("selected segments must use unique take UIDs")

    result = yaml.safe_load(yaml.safe_dump(base_config))
    result["DATASET"]["participant_uid"] = selection["participant_uid"]
    result["DATASET"]["cam_keys"] = [next(iter(cameras))]
    result["DATASET"]["take_uids"] = take_uids
    result["DATASET"]["detection_2d"] = selection["detector_2d"]
    if len(segments) == 1:
        segment = segments[0]
        result["DATASET"]["start_frame"] = segment["start_frame"]
        result["DATASET"]["end_frame_exclusive"] = segment["end_frame_exclusive"]
        result["DATASET"]["take_intervals"] = {}
    else:
        result["DATASET"]["start_frame"] = None
        result["DATASET"]["end_frame_exclusive"] = None
        result["DATASET"]["take_intervals"] = {
            segment["take_uid"]: [
                segment["start_frame"],
                segment["end_frame_exclusive"],
            ]
            for segment in segments
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create an OTTPA config from one validated selection record."
    )
    parser.add_argument("selection", type=Path)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = load_selection_record(args.selection)
    with args.base_config.open("r", encoding="utf-8") as handle:
        base_config = yaml.safe_load(handle)
    config = build_config(base_config, selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
