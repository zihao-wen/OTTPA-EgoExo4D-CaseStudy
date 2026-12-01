#!/usr/bin/env python3
"""Render a source-free four-panel baseline/Ours and error poster."""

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
    BLUE,
    ERROR_MAX_MM,
    GREEN,
    GRID,
    MUTED,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PANEL_BG,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    RED,
    SOURCE_FPS,
    TEXT,
    HeatmapMeshRenderer,
    color_vertices,
    draw_compact_legend,
    draw_mesh_panel,
    format_time,
    joint_errors,
    load_metric_file,
    load_prediction_file,
    panel_header,
    put_text_fit,
    reconstruct_mesh_sequence,
    required_camera_distance,
    sha256,
    ui,
    vertex_errors,
)


BLOCK_SIZE = 160
Y_MIN_MM = -16.0
Y_MAX_MM = 6.0


def block_means(values: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Average a per-frame series over sequential adaptation blocks."""
    edges = np.concatenate(
        (
            np.arange(0, len(values), block_size, dtype=np.int64),
            np.asarray([len(values)], dtype=np.int64),
        )
    )
    return np.asarray(
        [
            values[start:end].mean()
            for start, end in zip(edges[:-1], edges[1:])
        ],
        dtype=np.float64,
    )


def draw_error_chart(
    reference: np.ndarray,
    no_motion: np.ndarray,
    ours: np.ndarray,
    metric_label: str,
    accent: tuple[int, int, int],
    stream_index: int,
    total_frames: int,
) -> np.ndarray:
    """Render one block-level signed error-difference chart."""
    if total_frames <= 1 or not 0 <= stream_index < total_frames:
        raise ValueError("stream_index must be inside the evaluated stream")
    panel = np.empty((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    panel_header(
        panel,
        f"{metric_label}: Error difference vs progress",
        (
            "64 evaluated 160-frame blocks | difference from "
            "w/o Continuous Adaptation | negative is better"
        ),
        accent,
    )
    no_motion_blocks = block_means(no_motion - reference)
    ours_blocks = block_means(ours - reference)
    if (
        min(float(no_motion_blocks.min()), float(ours_blocks.min())) < Y_MIN_MM
        or max(float(no_motion_blocks.max()), float(ours_blocks.max())) > Y_MAX_MM
    ):
        raise ValueError(f"{metric_label} exceeds the fixed shared chart range")
    progress = np.linspace(0.0, 100.0, len(no_motion_blocks))
    current_progress = 100.0 * stream_index / (total_frames - 1)
    current_time = format_time(stream_index / SOURCE_FPS)
    total_time = format_time((total_frames - 1) / SOURCE_FPS)

    left, right = ui(72), PANEL_WIDTH - ui(24)
    top, bottom = ui(122), ui(398)

    def point(x_value: float, y_value: float) -> tuple[int, int]:
        x = int(left + x_value / 100.0 * (right - left))
        y = int(
            bottom
            - (y_value - Y_MIN_MM)
            / (Y_MAX_MM - Y_MIN_MM)
            * (bottom - top)
        )
        return x, y

    cv2.putText(
        panel,
        f"Time {current_time} / {total_time} | progress {current_progress:.1f}%",
        (left, ui(78)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41 * 1.5,
        TEXT,
        ui(1, 1),
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Error Diff. - {metric_label} (mm)",
        (left, ui(105)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46 * 1.5,
        TEXT,
        ui(1, 1),
        cv2.LINE_AA,
    )
    for tick in np.arange(Y_MIN_MM, Y_MAX_MM + 0.1, 2.0):
        _, y = point(0.0, float(tick))
        cv2.line(panel, (left, y), (right, y), GRID, ui(1, 1))
        cv2.putText(
            panel,
            f"{tick:.0f}",
            (ui(24), y + ui(4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 * 1.5,
            MUTED,
            ui(1, 1),
            cv2.LINE_AA,
        )
    for tick in (0, 20, 40, 60, 80, 100):
        x, _ = point(float(tick), 0.0)
        cv2.line(panel, (x, top), (x, bottom), GRID, ui(1, 1))
        cv2.putText(
            panel,
            str(tick),
            (x - ui(8), bottom + ui(19)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 * 1.5,
            MUTED,
            ui(1, 1),
            cv2.LINE_AA,
        )

    _, zero_y = point(0.0, 0.0)
    cv2.line(panel, (left, zero_y), (right, zero_y), GREEN, ui(2, 1), cv2.LINE_AA)
    no_motion_points = np.asarray(
        [
            point(float(x), float(y))
            for x, y in zip(progress, no_motion_blocks)
        ],
        dtype=np.int32,
    )
    ours_points = np.asarray(
        [
            point(float(x), float(y))
            for x, y in zip(progress, ours_blocks)
        ],
        dtype=np.int32,
    )
    cv2.polylines(
        panel,
        [no_motion_points],
        False,
        RED,
        ui(2, 1),
        cv2.LINE_AA,
    )
    cv2.polylines(
        panel,
        [ours_points],
        False,
        BLUE,
        ui(2, 1),
        cv2.LINE_AA,
    )
    x_cursor, _ = point(current_progress, 0.0)
    cv2.line(
        panel,
        (x_cursor, top),
        (x_cursor, bottom),
        TEXT,
        ui(1, 1),
        cv2.LINE_AA,
    )
    cv2.line(panel, (left, bottom), (right, bottom), MUTED, ui(1, 1))
    cv2.line(panel, (left, top), (left, bottom), MUTED, ui(1, 1))
    draw_compact_legend(panel, left + ui(4), bottom - ui(4))
    cv2.putText(
        panel,
        "Adaptation progress (%) | source timeline 00:00.00-05:40.53",
        (PANEL_WIDTH // 2 - ui(190), PANEL_HEIGHT - ui(27)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43 * 1.5,
        MUTED,
        ui(1, 1),
        cv2.LINE_AA,
    )
    return panel


def render_poster(
    reference_npz: Path,
    adapted_npz: Path,
    reference_csv: Path,
    adapted_csv: Path,
    no_motion_csv: Path,
    output: Path,
    report_path: Path,
    frame_index: int,
    gpu: str,
) -> dict[str, object]:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch
    from utils.cfg_human_models import cfg_hm

    reference_data = load_prediction_file(reference_npz)
    adapted_data = load_prediction_file(adapted_npz)
    reference_metrics = load_metric_file(reference_csv)
    adapted_metrics = load_metric_file(adapted_csv)
    no_motion_metrics = load_metric_file(no_motion_csv)
    frame_count = len(reference_metrics["mpjpe"])
    if frame_index < 0 or frame_index >= frame_count:
        raise ValueError("frame_index is outside the evaluated stream")

    smpl = cfg_hm.WRAP_SMPL_MODEL
    layer = smpl.layer["neutral"].cuda().eval()
    regressor = torch.from_numpy(smpl.smpl29_joint_regressor).float().cuda()
    skin_weights = layer.lbs_weights.detach().cpu().numpy().astype(np.float32)
    weight_sum = skin_weights.sum(axis=1)
    faces = np.asarray(layer.faces, dtype=np.int32)
    indices = np.asarray([frame_index], dtype=np.int64)
    reference_vertices, _ = reconstruct_mesh_sequence(
        reference_data["smpl_theta"],
        indices,
        layer,
        regressor,
    )
    adapted_vertices, _ = reconstruct_mesh_sequence(
        adapted_data["smpl_theta"],
        indices,
        layer,
        regressor,
    )
    camera_distance = required_camera_distance(
        (reference_vertices / 1000.0, adapted_vertices / 1000.0)
    )
    reference_error = joint_errors(
        reference_data["pred_joint_cam"][frame_index],
        reference_data["gt_joint_cam"][frame_index],
        reference_data["joint_cam_valid"][frame_index].astype(bool),
    )
    adapted_error = joint_errors(
        adapted_data["pred_joint_cam"][frame_index],
        reference_data["gt_joint_cam"][frame_index],
        reference_data["joint_cam_valid"][frame_index].astype(bool),
    )
    reference_colors = color_vertices(
        vertex_errors(reference_error, skin_weights, weight_sum),
        ERROR_MAX_MM,
    )
    adapted_colors = color_vertices(
        vertex_errors(adapted_error, skin_weights, weight_sum),
        ERROR_MAX_MM,
    )
    renderer = HeatmapMeshRenderer(faces, camera_distance)
    try:
        reference_render, adapted_render = renderer.render_pair(
            reference_vertices[0],
            reference_colors,
            adapted_vertices[0],
            adapted_colors,
            yaw_degrees=50.0,
        )
    finally:
        renderer.close()

    baseline_panel = draw_mesh_panel(
        reference_render,
        "Baseline: w/o Continuous Adaptation 3D Error Heatmap",
        f"Hip-centered | joint-derived surface error | MPJPE {reference_metrics['mpjpe'][frame_index]:.1f} mm",
        RED,
        True,
    )
    ours_panel = draw_mesh_panel(
        adapted_render,
        "Ours: OTTPA 3D Error Heatmap",
        f"Hip-centered | joint-derived surface error | MPJPE {adapted_metrics['mpjpe'][frame_index]:.1f} mm",
        GREEN,
        True,
    )
    pa_panel = draw_error_chart(
        reference_metrics["pa_mpjpe"],
        no_motion_metrics["pa_mpjpe"],
        adapted_metrics["pa_mpjpe"],
        "PA-MPJPE",
        BLUE,
        frame_index,
        frame_count,
    )
    mpjpe_panel = draw_error_chart(
        reference_metrics["mpjpe"],
        no_motion_metrics["mpjpe"],
        adapted_metrics["mpjpe"],
        "MPJPE",
        RED,
        frame_index,
        frame_count,
    )
    canvas = np.empty((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    canvas[:PANEL_HEIGHT, :PANEL_WIDTH] = baseline_panel
    canvas[:PANEL_HEIGHT, PANEL_WIDTH:] = ours_panel
    canvas[PANEL_HEIGHT:, :PANEL_WIDTH] = pa_panel
    canvas[PANEL_HEIGHT:, PANEL_WIDTH:] = mpjpe_panel

    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise RuntimeError(f"failed to write poster: {output}")
    report = {
        "output": str(output),
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "frame_index": frame_index,
        "source_video_frames_included": False,
        "panels": {
            "top_left": "Baseline: w/o Continuous Adaptation 3D Error Heatmap",
            "top_right": "Ours: OTTPA 3D Error Heatmap",
            "bottom_left": "PA-MPJPE: Error difference vs progress",
            "bottom_right": "MPJPE: Error difference vs progress",
        },
        "block_size": BLOCK_SIZE,
        "block_count": len(block_means(reference_metrics["mpjpe"])),
        "y_range_mm": [Y_MIN_MM, Y_MAX_MM],
        "error_scale_mm": [0.0, ERROR_MAX_MM],
        "camera_distance_m": camera_distance,
        "sha256": sha256(output),
        "size_bytes": output.stat().st_size,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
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
    parser.add_argument("--frame-index", type=int, default=6780)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    render_poster(
        reference_npz=args.reference_npz,
        adapted_npz=args.adapted_npz,
        reference_csv=args.reference_csv,
        adapted_csv=args.adapted_csv,
        no_motion_csv=args.no_motion_csv,
        output=args.output,
        report_path=args.report_json,
        frame_index=args.frame_index,
        gpu=args.gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
