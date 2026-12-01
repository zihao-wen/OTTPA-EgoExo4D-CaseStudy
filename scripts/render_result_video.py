#!/usr/bin/env python3
"""Render a 60-second, source-free Baseline/Ours/error four-panel demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(OTTPA_ROOT))

from render_heatmap_quad import (  # noqa: E402
    ERROR_MAX_MM,
    GREEN,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    RED,
    SOURCE_FPS,
    FFmpegWriter,
    HeatmapMeshRenderer,
    color_vertices,
    draw_mesh_panel,
    format_time,
    joint_errors,
    load_metric_file,
    load_prediction_file,
    reconstruct_mesh_sequence,
    required_camera_distance,
    sha256,
    vertex_errors,
)
from render_static_four_panel import draw_error_chart  # noqa: E402


SEGMENTS = (
    ("FRONT", 0, 600),
    ("BEST IMPROVEMENT", 6240, 6840),
    ("END", 9617, 10217),
)


def sampled_indices(frame_step: int) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Return concatenated sampled frames and their segment metadata."""
    indices = []
    metadata = []
    for label, start, end in SEGMENTS:
        segment_indices = np.arange(start, end, frame_step, dtype=np.int64)
        if len(segment_indices) == 0:
            raise ValueError(f"empty segment: {label}")
        indices.append(segment_indices)
        metadata.append(
            {
                "label": label,
                "start_frame": start,
                "end_frame_exclusive": end,
                "frame_count": len(segment_indices),
                "video_time_range": {
                    "start_seconds": start / SOURCE_FPS,
                    "end_seconds": end / SOURCE_FPS,
                },
            }
        )
    return np.concatenate(indices), metadata


def render_video(
    reference_npz: Path,
    adapted_npz: Path,
    reference_csv: Path,
    adapted_csv: Path,
    no_motion_csv: Path,
    output: Path,
    report_path: Path,
    frame_step: int,
    output_fps: float,
    crf: int,
    gpu: str,
) -> dict[str, object]:
    """Render the public 3D-only demonstration video."""
    if frame_step <= 0 or output_fps <= 0:
        raise ValueError("frame_step and output_fps must be positive")
    sampled, segment_report = sampled_indices(frame_step)
    reference_data = load_prediction_file(reference_npz)
    adapted_data = load_prediction_file(adapted_npz)
    reference_metrics = load_metric_file(reference_csv)
    adapted_metrics = load_metric_file(adapted_csv)
    no_motion_metrics = load_metric_file(no_motion_csv)
    frame_count = len(reference_metrics["mpjpe"])
    if int(sampled.max()) >= frame_count:
        raise ValueError("sampled frame exceeds evaluated stream")

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    from utils.cfg_human_models import cfg_hm

    smpl = cfg_hm.WRAP_SMPL_MODEL
    layer = smpl.layer["neutral"].cuda().eval()
    regressor = torch.from_numpy(smpl.smpl29_joint_regressor).float().cuda()
    skin_weights = layer.lbs_weights.detach().cpu().numpy().astype(np.float32)
    weight_sum = skin_weights.sum(axis=1)
    faces = np.asarray(layer.faces, dtype=np.int32)

    print(f"Reconstructing {len(sampled)} Baseline meshes", flush=True)
    reference_vertices, _ = reconstruct_mesh_sequence(
        reference_data["smpl_theta"],
        sampled,
        layer,
        regressor,
    )
    print(f"Reconstructing {len(sampled)} Ours meshes", flush=True)
    adapted_vertices, _ = reconstruct_mesh_sequence(
        adapted_data["smpl_theta"],
        sampled,
        layer,
        regressor,
    )
    camera_distance = required_camera_distance(
        (reference_vertices / 1000.0, adapted_vertices / 1000.0)
    )
    print(f"Shared camera distance: {camera_distance:.3f} m", flush=True)

    mesh_renderer = HeatmapMeshRenderer(faces, camera_distance)
    writer = FFmpegWriter(output, output_fps, OUTPUT_WIDTH, OUTPUT_HEIGHT, crf)
    segment_index = 0
    try:
        for output_index, stream_index in enumerate(sampled):
            while (
                segment_index + 1 < len(segment_report)
                and int(stream_index)
                >= int(segment_report[segment_index]["end_frame_exclusive"])
            ):
                segment_index += 1
            segment = segment_report[segment_index]
            reference_error = joint_errors(
                reference_data["pred_joint_cam"][stream_index],
                reference_data["gt_joint_cam"][stream_index],
                reference_data["joint_cam_valid"][stream_index].astype(bool),
            )
            adapted_error = joint_errors(
                adapted_data["pred_joint_cam"][stream_index],
                reference_data["gt_joint_cam"][stream_index],
                reference_data["joint_cam_valid"][stream_index].astype(bool),
            )
            reference_colors = color_vertices(
                vertex_errors(reference_error, skin_weights, weight_sum),
                ERROR_MAX_MM,
            )
            adapted_colors = color_vertices(
                vertex_errors(adapted_error, skin_weights, weight_sum),
                ERROR_MAX_MM,
            )
            reference_render, adapted_render = mesh_renderer.render_pair(
                reference_vertices[output_index],
                reference_colors,
                adapted_vertices[output_index],
                adapted_colors,
                yaw_degrees=50.0,
            )
            source_seconds = int(stream_index) / SOURCE_FPS
            baseline_panel = draw_mesh_panel(
                reference_render,
                "Baseline: w/o Continuous Adaptation 3D Error Heatmap",
                (
                    "Hip-centered | joint-derived error | "
                    f"MPJPE {reference_metrics['mpjpe'][stream_index]:.1f} mm | "
                    f"{segment['label']} {format_time(source_seconds)}"
                ),
                RED,
                True,
            )
            ours_panel = draw_mesh_panel(
                adapted_render,
                "Ours: OTTPA 3D Error Heatmap",
                (
                    "Hip-centered | joint-derived error | "
                    f"MPJPE {adapted_metrics['mpjpe'][stream_index]:.1f} mm | "
                    f"{segment['label']} {format_time(source_seconds)}"
                ),
                GREEN,
                True,
            )
            pa_panel = draw_error_chart(
                reference_metrics["pa_mpjpe"],
                no_motion_metrics["pa_mpjpe"],
                adapted_metrics["pa_mpjpe"],
                "PA-MPJPE",
                GREEN,
                int(stream_index),
                frame_count,
            )
            mpjpe_panel = draw_error_chart(
                reference_metrics["mpjpe"],
                no_motion_metrics["mpjpe"],
                adapted_metrics["mpjpe"],
                "MPJPE",
                RED,
                int(stream_index),
                frame_count,
            )
            canvas = np.empty((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
            canvas[:PANEL_HEIGHT, :PANEL_WIDTH] = baseline_panel
            canvas[:PANEL_HEIGHT, PANEL_WIDTH:] = ours_panel
            canvas[PANEL_HEIGHT:, :PANEL_WIDTH] = pa_panel
            canvas[PANEL_HEIGHT:, PANEL_WIDTH:] = mpjpe_panel
            writer.write(canvas)
            if (output_index + 1) % 150 == 0:
                print(f"rendered {output_index + 1}/{len(sampled)}", flush=True)
    finally:
        writer.close()
        mesh_renderer.close()

    duration = len(sampled) / output_fps
    if abs(duration - 60.0) > 1e-9:
        raise ValueError(f"expected 60-second output; got {duration}")
    report = {
        "output": str(output),
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "fps": output_fps,
        "frame_count": len(sampled),
        "duration_seconds": duration,
        "frame_step": frame_step,
        "segments": segment_report,
        "source_video_frames_included": False,
        "panels": {
            "top_left": "Baseline 3D error heatmap",
            "top_right": "Ours OTTPA 3D error heatmap",
            "bottom_left": "PA-MPJPE error difference",
            "bottom_right": "MPJPE error difference",
        },
        "sha256": sha256(output),
        "size_bytes": output.stat().st_size,
        "codec": "H.264/libx264",
        "crf": crf,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--adapted-npz", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--adapted-csv", type=Path, required=True)
    parser.add_argument("--no-motion-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--frame-step", type=int, default=2)
    parser.add_argument("--output-fps", type=float, default=15.0)
    parser.add_argument("--crf", type=int, default=22)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    render_video(
        reference_npz=args.reference_npz,
        adapted_npz=args.adapted_npz,
        reference_csv=args.reference_csv,
        adapted_csv=args.adapted_csv,
        no_motion_csv=args.no_motion_csv,
        output=args.output,
        report_path=args.report_json,
        frame_step=args.frame_step,
        output_fps=args.output_fps,
        crf=args.crf,
        gpu=args.gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
