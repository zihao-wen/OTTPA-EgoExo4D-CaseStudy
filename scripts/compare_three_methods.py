#!/usr/bin/env python3
"""Compare the two paper ablations against the full OTTPA method."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from compare_runs import read_metrics, summarize_runs


def compare_three(
    reference: list[dict[str, float | int]],
    no_motion: list[dict[str, float | int]],
    ours: list[dict[str, float | int]],
    block_size: int,
) -> dict:
    no_motion_summary = summarize_runs(
        reference,
        no_motion,
        block_size=block_size,
    )
    ours_summary = summarize_runs(
        reference,
        ours,
        block_size=block_size,
    )
    reference_mpjpe = [float(row["mpjpe_mm"]) for row in reference]
    reference_pa = [float(row["pa_mpjpe_mm"]) for row in reference]
    per_block = []
    for no_motion_block, ours_block in zip(
        no_motion_summary["per_block"],
        ours_summary["per_block"],
    ):
        if no_motion_block["block_id"] != ours_block["block_id"]:
            raise ValueError("block order mismatch")
        if no_motion_block["baseline_mpjpe_mm"] != ours_block["baseline_mpjpe_mm"]:
            raise ValueError("reference block means differ")
        per_block.append(
            {
                "block_id": no_motion_block["block_id"],
                "frame_count": no_motion_block["frame_count"],
                "reference_mpjpe_mm": no_motion_block["baseline_mpjpe_mm"],
                "no_motion_mpjpe_mm": no_motion_block["adapted_mpjpe_mm"],
                "ours_mpjpe_mm": ours_block["adapted_mpjpe_mm"],
                "no_motion_minus_reference_mpjpe_mm": no_motion_block[
                    "mpjpe_delta_mm"
                ],
                "ours_minus_reference_mpjpe_mm": ours_block["mpjpe_delta_mm"],
                "reference_pa_mpjpe_mm": no_motion_block[
                    "baseline_pa_mpjpe_mm"
                ],
                "no_motion_pa_mpjpe_mm": no_motion_block[
                    "adapted_pa_mpjpe_mm"
                ],
                "ours_pa_mpjpe_mm": ours_block["adapted_pa_mpjpe_mm"],
                "no_motion_minus_reference_pa_mpjpe_mm": (
                    no_motion_block["adapted_pa_mpjpe_mm"]
                    - no_motion_block["baseline_pa_mpjpe_mm"]
                ),
                "ours_minus_reference_pa_mpjpe_mm": (
                    ours_block["adapted_pa_mpjpe_mm"]
                    - ours_block["baseline_pa_mpjpe_mm"]
                ),
            }
        )
    return {
        "valid": True,
        "frame_count": len(reference),
        "block_size": block_size,
        "reference": {
            "name": "w/o Continuous Adaptation",
            "mpjpe_mm": float(sum(reference_mpjpe) / len(reference_mpjpe)),
            "pa_mpjpe_mm": float(sum(reference_pa) / len(reference_pa)),
        },
        "no_motion": no_motion_summary,
        "ours_full": ours_summary,
        "block_count": len(per_block),
        "per_block": per_block,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", type=Path)
    parser.add_argument("no_motion_csv", type=Path)
    parser.add_argument("ours_csv", type=Path)
    parser.add_argument("--block-size", type=int, default=160)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-blocks", type=Path, required=True)
    args = parser.parse_args()
    report = compare_three(
        read_metrics(args.reference_csv),
        read_metrics(args.no_motion_csv),
        read_metrics(args.ours_csv),
        args.block_size,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output_blocks.parent.mkdir(parents=True, exist_ok=True)
    with args.output_blocks.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(report["per_block"][0]))
        writer.writeheader()
        writer.writerows(report["per_block"])
    print(json.dumps({k: v for k, v in report.items() if k != "per_block"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
