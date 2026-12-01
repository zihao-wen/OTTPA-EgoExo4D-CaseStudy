#!/usr/bin/env python3
"""Render a four-panel input and joint-derived SMPL error video."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(OTTPA_ROOT))

from render_comparison_video import parse_frame_number  # noqa: E402


EVAL_JOINTS = (1, 2, 4, 5, 7, 8, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28)
UI_SCALE = 1.5
PANEL_WIDTH = int(round(640 * UI_SCALE))
PANEL_HEIGHT = int(round(480 * UI_SCALE))
OUTPUT_WIDTH = PANEL_WIDTH * 2
OUTPUT_HEIGHT = PANEL_HEIGHT * 2
SOURCE_FPS = 30.0
ERROR_MAX_MM = 500.0
BACKGROUND = (14, 18, 23)
PANEL_BG = (27, 31, 38)
GRID = (57, 63, 72)
TEXT = (240, 243, 246)
MUTED = (166, 174, 184)
GREEN = (80, 220, 120)
BLUE = (235, 170, 70)
ORANGE = (65, 150, 255)
RED = (75, 75, 235)


def ui(value: float, minimum: int = 0) -> int:
    return max(minimum, int(round(value * UI_SCALE)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metric_file(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    frames = np.asarray([int(row["frame_index"]) for row in rows])
    if not np.array_equal(frames, np.arange(len(rows))):
        raise ValueError(f"{path}: frame indices must be complete stream order")
    return {
        "mpjpe": np.asarray([float(row["mpjpe_mm"]) for row in rows]),
        "pa_mpjpe": np.asarray([float(row["pa_mpjpe_mm"]) for row in rows]),
    }


def load_prediction_file(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = ("pred_joint_cam", "gt_joint_cam", "joint_cam_valid", "smpl_theta")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"{path}: missing {missing}")
        return {key: np.asarray(data[key]) for key in required}


def root_align(values: np.ndarray, root_indices: tuple[int, int] = (1, 2)) -> np.ndarray:
    root = values[:, root_indices, :].mean(axis=1, keepdims=True)
    return values - root


def reconstruct_mesh_sequence(
    theta: np.ndarray,
    indices: np.ndarray,
    layer: object,
    regressor: object,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from utils.geometry import axis_angle_to_matrix

    output_vertices = np.empty((len(indices), 6890, 3), dtype=np.float32)
    output_joints = np.empty((len(indices), 29, 3), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            end = min(start + 128, len(indices))
            batch = torch.from_numpy(theta[indices[start:end]]).float().cuda()
            pose = axis_angle_to_matrix(batch[:, :72].reshape(-1, 24, 3))
            output = layer(
                betas=batch[:, 72:82],
                body_pose=pose[:, 1:],
                global_orient=pose[:, 0:1],
            )
            vertices = output.vertices * 1000.0
            joints = torch.matmul(regressor[None, :, :], vertices)
            hip_root = joints[:, (1, 2), :].mean(dim=1, keepdim=True)
            output_vertices[start:end] = (vertices - hip_root).cpu().numpy()
            output_joints[start:end] = (joints - hip_root).cpu().numpy()
    if not np.isfinite(output_vertices).all() or not np.isfinite(output_joints).all():
        raise FloatingPointError("SMPL reconstruction produced non-finite values")
    return output_vertices, output_joints


def joint_errors(predicted: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    predicted = root_align(predicted[None])[0]
    target = root_align(target[None])[0]
    errors = np.linalg.norm(predicted - target, axis=1)
    errors = np.where(valid, errors, np.nan)
    median = float(np.nanmedian(errors))
    return np.where(np.isfinite(errors), errors, median)


def joint24_errors(errors29: np.ndarray) -> np.ndarray:
    hips = errors29[[1, 2]].mean()
    shoulders = errors29[[16, 17]].mean()
    face = errors29[[24, 25, 26, 27, 28]].mean()
    return np.asarray(
        [
            hips,
            errors29[1],
            errors29[2],
            0.5 * (hips + shoulders),
            errors29[4],
            errors29[5],
            0.5 * (hips + shoulders),
            errors29[7],
            errors29[8],
            shoulders,
            errors29[7],
            errors29[8],
            shoulders,
            errors29[16],
            errors29[17],
            face,
            errors29[16],
            errors29[17],
            errors29[18],
            errors29[19],
            errors29[20],
            errors29[21],
            errors29[20],
            errors29[21],
        ],
        dtype=np.float32,
    )


def vertex_errors(
    errors29: np.ndarray,
    skin_weights: np.ndarray,
    weight_sum: np.ndarray,
) -> np.ndarray:
    return skin_weights @ joint24_errors(errors29) / weight_sum


def color_vertices(errors_mm: np.ndarray, maximum_mm: float) -> np.ndarray:
    normalized = np.clip(errors_mm / maximum_mm, 0.0, 1.0)
    indices = np.rint(normalized * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(indices[:, None], cv2.COLORMAP_TURBO)[:, 0, :]
    rgba = np.empty((len(errors_mm), 4), dtype=np.uint8)
    rgba[:, :3] = bgr[:, ::-1]
    rgba[:, 3] = 255
    return rgba


def shade_vertex_colors(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
) -> np.ndarray:
    """Apply fixed camera-relative diffuse shading to encoded error colors."""
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )
    normals = mesh.vertex_normals
    key = np.asarray([0.45, 0.55, -0.70], dtype=np.float32)
    key /= np.linalg.norm(key)
    fill = np.asarray([-0.75, 0.20, -0.62], dtype=np.float32)
    fill /= np.linalg.norm(fill)
    key_light = np.clip(normals @ key, 0.0, 1.0)
    fill_light = np.clip(normals @ fill, 0.0, 1.0)
    shade = np.clip(0.22 + 0.78 * key_light + 0.24 * fill_light, 0.18, 1.10)
    shaded = colors.copy()
    shaded[:, :3] = np.clip(
        shaded[:, :3].astype(np.float32) * shade[:, None],
        0,
        255,
    ).astype(np.uint8)
    return shaded


def display_vertices(vertices: np.ndarray, yaw_degrees: float = 22.0) -> np.ndarray:
    """Convert camera Y-down to a yawed Y-up perspective view."""
    result = vertices.copy()
    result[:, 1] *= -1.0
    result /= 1000.0
    angle = np.deg2rad(yaw_degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    x = result[:, 0].copy()
    z = result[:, 2].copy()
    result[:, 0] = cosine * x + sine * z
    result[:, 2] = -sine * x + cosine * z
    return result


def required_camera_distance(
    vertex_sets: tuple[np.ndarray, ...],
    yfov_degrees: float = 36.0,
    margin: float = 0.76,
) -> float:
    """Return a conservative shared camera distance for all provided meshes."""
    cotangent = 1.0 / np.tan(np.deg2rad(yfov_degrees) / 2.0)
    required = []
    for vertices in vertex_sets:
        if not np.isfinite(vertices).all():
            raise ValueError("vertices must be finite")
        horizontal_radius = np.sqrt(
            vertices[..., 0] ** 2 + vertices[..., 2] ** 2
        )
        vertical_extent = np.abs(vertices[..., 1])
        required.append(
            float((horizontal_radius + vertical_extent * cotangent / margin).max())
        )
    return max(required) + 0.15


class HeatmapMeshRenderer:
    def __init__(self, faces: np.ndarray, camera_distance: float) -> None:
        import pyrender

        self.pyrender = pyrender
        self.faces = faces
        self.renderer = pyrender.OffscreenRenderer(
            (PANEL_WIDTH - ui(100)) * 2,
            PANEL_HEIGHT - ui(65),
        )
        self.camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(36.0), znear=0.05, zfar=10.0)
        self.camera_pose = np.eye(4)
        self.camera_pose[2, 3] = camera_distance
        aspect = (PANEL_WIDTH - ui(100)) * 2 / (PANEL_HEIGHT - ui(65))
        self.horizontal_half_width = (
            camera_distance * np.tan(np.deg2rad(36.0) / 2.0) * aspect
        )
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.8,
            doubleSided=True,
        )
        self.baseline_primitive = pyrender.Primitive(
            positions=np.zeros((6890, 3), dtype=np.float32),
            normals=np.zeros((6890, 3), dtype=np.float32),
            color_0=np.ones((6890, 4), dtype=np.float32),
            indices=faces,
            material=material,
            mode=pyrender.constants.GLTF.TRIANGLES,
        )
        self.adapted_primitive = pyrender.Primitive(
            positions=np.zeros((6890, 3), dtype=np.float32),
            normals=np.zeros((6890, 3), dtype=np.float32),
            color_0=np.ones((6890, 4), dtype=np.float32),
            indices=faces,
            material=material,
            mode=pyrender.constants.GLTF.TRIANGLES,
        )
        self.baseline_mesh = pyrender.Mesh([self.baseline_primitive])
        self.adapted_mesh = pyrender.Mesh([self.adapted_primitive])
        self.scene = pyrender.Scene(
            bg_color=[0.96, 0.965, 0.98, 1.0],
            ambient_light=[0.28, 0.28, 0.28],
        )
        self.scene.add(self.baseline_mesh)
        self.scene.add(self.adapted_mesh)
        self.scene.add(self.camera, pose=self.camera_pose)
        self.scene.add(
            pyrender.DirectionalLight(color=np.ones(3), intensity=3.4),
            pose=self.camera_pose,
        )
        fill_pose = np.eye(4)
        fill_pose[:3, :3] = np.asarray(
            [[0.8, 0.0, -0.6], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]],
            dtype=np.float64,
        )
        fill_pose[2, 3] = 2.0
        self.scene.add(
            pyrender.DirectionalLight(color=np.ones(3), intensity=2.4),
            pose=fill_pose,
        )
        self.baseline_primitive._add_to_context()
        self.adapted_primitive._add_to_context()
        self.renderer._renderer._meshes.add(self.baseline_mesh)
        self.renderer._renderer._meshes.add(self.adapted_mesh)

    def close(self) -> None:
        self.renderer.delete()

    def _update_primitive(
        self,
        primitive: object,
        vertices: np.ndarray,
        colors: np.ndarray,
        yaw_degrees: float,
        x_offset: float,
    ) -> None:
        import trimesh

        display = display_vertices(vertices, yaw_degrees)
        display[:, 0] += x_offset
        colors = shade_vertex_colors(display, self.faces, colors)
        mesh = trimesh.Trimesh(
            vertices=display,
            faces=self.faces,
            process=False,
        )
        primitive.positions = mesh.vertices
        primitive.normals = mesh.vertex_normals
        primitive.color_0 = colors.astype(np.float32) / 255.0
        vertex_data = np.hstack(
            (
                primitive.positions,
                primitive.normals,
                primitive.color_0,
            )
        ).astype(np.float32)
        from OpenGL import GL

        GL.glBindVertexArray(primitive._vaid)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, primitive._buffers[0])
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER,
            vertex_data.nbytes,
            np.ascontiguousarray(vertex_data.flatten()),
            GL.GL_DYNAMIC_DRAW,
        )
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glBindVertexArray(0)

    def render_pair(
        self,
        baseline_vertices: np.ndarray,
        baseline_colors: np.ndarray,
        adapted_vertices: np.ndarray,
        adapted_colors: np.ndarray,
        yaw_degrees: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._update_primitive(
            self.baseline_primitive,
            baseline_vertices,
            baseline_colors,
            yaw_degrees,
            -0.5 * self.horizontal_half_width,
        )
        self._update_primitive(
            self.adapted_primitive,
            adapted_vertices,
            adapted_colors,
            yaw_degrees,
            0.5 * self.horizontal_half_width,
        )
        color, _ = self.renderer.render(
            self.scene,
            flags=self.pyrender.RenderFlags.RGBA,
        )
        image = cv2.cvtColor(color, cv2.COLOR_RGBA2BGR)
        split = image.shape[1] // 2
        return image[:, :split], image[:, split:]


def panel_header(canvas: np.ndarray, title: str, subtitle: str, accent: tuple[int, int, int]) -> None:
    cv2.rectangle(canvas, (0, 0), (PANEL_WIDTH - 1, PANEL_HEIGHT - 1), PANEL_BG, -1)
    cv2.rectangle(canvas, (0, 0), (PANEL_WIDTH - 1, ui(4)), accent, -1)
    put_text_fit(
        canvas,
        title,
        (ui(16), ui(28)),
        PANEL_WIDTH - ui(32),
        0.68 * UI_SCALE,
        TEXT,
        ui(2, 1),
    )
    put_text_fit(
        canvas,
        subtitle,
        (ui(16), ui(50)),
        PANEL_WIDTH - ui(32),
        0.46 * UI_SCALE,
        MUTED,
        ui(1, 1),
    )


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    output = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    output[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return output


def draw_progress_timeline(
    panel: np.ndarray,
    stream_index: int,
    total_frames: int,
    range_label: str,
) -> None:
    elapsed = stream_index / SOURCE_FPS
    duration = (total_frames - 1) / SOURCE_FPS
    progress = stream_index / (total_frames - 1)
    overlay = panel.copy()
    cv2.rectangle(
        overlay,
        (0, PANEL_HEIGHT - ui(72)),
        (PANEL_WIDTH, PANEL_HEIGHT),
        (0, 0, 0),
        -1,
    )
    panel[:] = cv2.addWeighted(overlay, 0.72, panel, 0.28, 0)
    cv2.putText(
        panel,
        f"{format_time(elapsed)} / {format_time(duration)}  ({progress * 100:.1f}%) | frame {stream_index}",
        (ui(16), PANEL_HEIGHT - ui(43)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58 * UI_SCALE,
        TEXT,
        ui(2, 1),
        cv2.LINE_AA,
    )
    put_text_fit(
        panel,
        range_label,
        (ui(16), PANEL_HEIGHT - ui(17)),
        PANEL_WIDTH - ui(32),
        0.42 * UI_SCALE,
        MUTED,
        ui(1, 1),
    )
    x0, x1, y = ui(16), PANEL_WIDTH - ui(16), PANEL_HEIGHT - ui(6)
    cv2.line(panel, (x0, y), (x1, y), (72, 78, 86), ui(3, 1))
    cv2.line(
        panel,
        (x0, y),
        (x0 + int((x1 - x0) * progress), y),
        GREEN,
        ui(3, 1),
    )


def put_text_fit(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    max_width: int,
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    minimum_size = 0.25 * UI_SCALE
    size = max(minimum_size, font_scale)
    while size > minimum_size:
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)[0][0]
        if width <= max_width:
            break
        size -= 0.02 * UI_SCALE
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        color,
        thickness,
        cv2.LINE_AA,
    )


def format_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"


def draw_mesh_panel(
    rendered: np.ndarray,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    draw_colorbar: bool,
) -> np.ndarray:
    panel = np.empty((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    panel_header(panel, title, subtitle, accent)
    x, y = ui(20), ui(60)
    panel[y : y + rendered.shape[0], x : x + rendered.shape[1]] = rendered
    if draw_colorbar:
        bar_x, bar_y, bar_w, bar_h = (
            PANEL_WIDTH - ui(38),
            ui(100),
            ui(12, 1),
            ui(250),
        )
        gradient = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
        colorbar = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
        panel[bar_y : bar_y + bar_h, bar_x : bar_x + bar_w] = colorbar
        cv2.rectangle(
            panel,
            (bar_x, bar_y),
            (bar_x + bar_w, bar_y + bar_h),
            MUTED,
            ui(1, 1),
        )
        cv2.putText(
            panel,
            f"{ERROR_MAX_MM:.0f}",
            (bar_x - ui(17), bar_y - ui(8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * UI_SCALE,
            TEXT,
            ui(1, 1),
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "0",
            (bar_x + ui(2), bar_y + bar_h + ui(17)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 * UI_SCALE,
            TEXT,
            ui(1, 1),
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            "mm",
            (bar_x - ui(14), bar_y + bar_h + ui(39)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40 * UI_SCALE,
            MUTED,
            ui(1, 1),
            cv2.LINE_AA,
        )
    return panel


def draw_progress_chart(
    baseline_mpjpe: np.ndarray,
    adapted_mpjpe: np.ndarray,
    baseline_pa: np.ndarray,
    adapted_pa: np.ndarray,
    ablated_mpjpe: np.ndarray,
    ablated_pa: np.ndarray,
    stream_index: int,
) -> np.ndarray:
    panel = np.empty((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    panel_header(
        panel,
        "Error difference versus adaptation progress",
        "",
        GREEN,
    )
    block_edges = np.concatenate(
        (
            np.arange(0, len(adapted_pa), 160, dtype=np.int64),
            np.asarray([len(adapted_pa)], dtype=np.int64),
        )
    )

    def block_difference(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                values[start:end].mean() - reference[start:end].mean()
                for start, end in zip(block_edges[:-1], block_edges[1:])
            ],
            dtype=np.float64,
        )

    mpjpe_delta = block_difference(adapted_mpjpe, baseline_mpjpe)
    pa_delta = block_difference(adapted_pa, baseline_pa)
    ablated_mpjpe_delta = block_difference(ablated_mpjpe, baseline_mpjpe)
    ablated_pa_delta = block_difference(ablated_pa, baseline_pa)
    x_blocks = np.linspace(0.0, 100.0, len(mpjpe_delta))
    progress = 100.0 * stream_index / (len(adapted_pa) - 1)
    block_index = int(np.abs(x_blocks - progress).argmin())
    left, right = ui(66), PANEL_WIDTH - ui(24)

    def draw_mini_chart(
        values: np.ndarray,
        ablated_values: np.ndarray,
        title: str,
        top: int,
        bottom: int,
        show_x_labels: bool,
        y_min: float,
        y_max: float,
    ) -> None:
        combined = np.concatenate((values, ablated_values))
        if combined.min() < y_min or combined.max() > y_max:
            raise ValueError(
                f"progress difference exceeds the fixed {y_min:g} to "
                f"{y_max:g} mm chart range"
            )

        def point(progress_value: float, value: float) -> tuple[int, int]:
            x = int(left + progress_value / 100.0 * (right - left))
            y = int(bottom - (value - y_min) / (y_max - y_min) * (bottom - top))
            return x, y

        cv2.putText(
            panel,
            title,
            (left, top - ui(8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40 * UI_SCALE,
            TEXT,
            ui(1, 1),
            cv2.LINE_AA,
        )
        for value in np.arange(y_min, y_max + 0.1, 2.0):
            _, y = point(0, value)
            cv2.line(panel, (left, y), (right, y), GRID, 1)
            cv2.putText(
                panel,
                f"{value:.0f}",
                (ui(23), y + ui(4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36 * UI_SCALE,
                MUTED,
                ui(1, 1),
                cv2.LINE_AA,
            )
        for progress_value in (0, 20, 40, 60, 80, 100):
            x, _ = point(progress_value, 0)
            cv2.line(panel, (x, top), (x, bottom), GRID, 1)
            if show_x_labels:
                cv2.putText(
                    panel,
                    str(progress_value),
                    (x - ui(9), bottom + ui(18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36 * UI_SCALE,
                    MUTED,
                    ui(1, 1),
                    cv2.LINE_AA,
                )
        _, zero_y = point(0, 0)
        cv2.line(
            panel,
            (left, zero_y),
            (right, zero_y),
            GREEN,
            ui(2, 1),
            cv2.LINE_AA,
        )
        points = [
            point(float(x), float(y)) for x, y in zip(x_blocks, values)
        ]
        ablated_points = [
            point(float(x), float(y))
            for x, y in zip(x_blocks, ablated_values)
        ]
        cv2.polylines(
            panel,
            [np.asarray(ablated_points)],
            False,
            RED,
            ui(2, 1),
            cv2.LINE_AA,
        )
        cv2.polylines(
            panel,
            [np.asarray(points)],
            False,
            BLUE,
            ui(2, 1),
            cv2.LINE_AA,
        )
        x_cursor, _ = point(progress, 0)
        cv2.line(
            panel,
            (x_cursor, top),
            (x_cursor, bottom),
            TEXT,
            ui(1, 1),
        )
        cv2.circle(
            panel,
            ablated_points[block_index],
            ui(4, 1),
            RED,
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            panel,
            points[block_index],
            ui(4, 1),
            BLUE,
            -1,
            cv2.LINE_AA,
        )
        cv2.line(panel, (left, bottom), (right, bottom), MUTED, ui(1, 1))
        cv2.line(panel, (left, top), (left, bottom), MUTED, ui(1, 1))
        draw_compact_legend(panel, left + ui(3), bottom - ui(3))

    draw_mini_chart(
        pa_delta,
        ablated_pa_delta,
        "Error Diff. - PA-MPJPE (mm)",
        ui(104),
        ui(232),
        False,
        -16.0,
        6.0,
    )
    draw_mini_chart(
        mpjpe_delta,
        ablated_mpjpe_delta,
        "Error Diff. - MPJPE (mm)",
        ui(266),
        ui(414),
        True,
        -16.0,
        6.0,
    )
    cv2.putText(
        panel,
        "Adaptation progress (%)",
        (PANEL_WIDTH // 2 - ui(76), PANEL_HEIGHT - ui(13)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46 * UI_SCALE,
        MUTED,
        ui(1, 1),
        cv2.LINE_AA,
    )

    tooltip = (
        f"t={format_time(stream_index / SOURCE_FPS)} | "
        f"dMPJPE {adapted_mpjpe[stream_index] - baseline_mpjpe[stream_index]:+.1f} | "
        f"dPA-MPJPE {adapted_pa[stream_index] - baseline_pa[stream_index]:+.1f} mm"
    )
    tooltip_scale = 0.60 * UI_SCALE
    text_thickness = ui(1, 1)
    (tooltip_width, tooltip_text_height), tooltip_text_baseline = cv2.getTextSize(
        tooltip,
        cv2.FONT_HERSHEY_SIMPLEX,
        tooltip_scale,
        text_thickness,
    )
    title_font_scale = 0.68 * UI_SCALE
    (_, header_title_height), header_title_baseline = cv2.getTextSize(
        "Error difference versus adaptation progress",
        cv2.FONT_HERSHEY_SIMPLEX,
        title_font_scale,
        ui(2, 1),
    )
    header_title_bottom = ui(28) + header_title_baseline
    chart_title_y = ui(104) - ui(8)
    (_, chart_title_height), _ = cv2.getTextSize(
        "Error Diff. - PA-MPJPE (mm)",
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40 * UI_SCALE,
        ui(1, 1),
    )
    chart_title_top = chart_title_y - chart_title_height
    tooltip_padding = ui(4)
    tooltip_text_x = left + ui(7)
    if tooltip_text_x + tooltip_width > right - ui(4):
        raise ValueError("tooltip exceeds the chart width")
    text_mask = np.zeros(panel.shape[:2], dtype=np.uint8)
    cv2.putText(
        text_mask,
        tooltip,
        (tooltip_text_x, tooltip_text_height + tooltip_text_baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        tooltip_scale,
        255,
        text_thickness,
        cv2.LINE_AA,
    )
    _, visible_x = np.nonzero(text_mask)
    tooltip_left = int(visible_x.min()) - tooltip_padding
    tooltip_right = int(visible_x.max()) + tooltip_padding
    tooltip_height = (
        tooltip_text_height
        + tooltip_text_baseline
        + 2 * tooltip_padding
    )
    available_height = chart_title_top - header_title_bottom
    if tooltip_height > available_height:
        raise ValueError("tooltip cannot fit between chart titles")
    tooltip_top = header_title_bottom + (available_height - tooltip_height) // 2
    tooltip_text_y = tooltip_top + tooltip_padding + tooltip_text_height
    tooltip_bottom = tooltip_text_y + tooltip_text_baseline + tooltip_padding
    cv2.rectangle(
        panel,
        (tooltip_left, tooltip_top),
        (tooltip_right, tooltip_bottom),
        (13, 16, 21),
        -1,
    )
    cv2.rectangle(
        panel,
        (tooltip_left, tooltip_top),
        (tooltip_right, tooltip_bottom),
        GRID,
        ui(1, 1),
    )
    put_text_fit(
        panel,
        tooltip,
        (tooltip_text_x, tooltip_text_y),
        max(1, right - ui(4) - tooltip_text_x),
        tooltip_scale,
        TEXT,
        text_thickness,
    )
    return panel


def draw_compact_legend(
    panel: np.ndarray,
    left: int,
    bottom: int,
) -> None:
    entries = (
        (GREEN, "w/o Continuous Adaptation"),
        (RED, "w/o Motion Discretization"),
        (BLUE, "Ours Full"),
    )
    text_scale = 0.27 * UI_SCALE
    text_width = max(
        cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            ui(1, 1),
        )[0][0]
        for _, label in entries
    )
    swatch_x = ui(3)
    swatch_width = ui(13)
    swatch_gap = ui(3)
    right_padding = ui(3)
    width = swatch_x + swatch_width + swatch_gap + text_width + right_padding
    height = ui(49)
    top = bottom - height
    overlay = panel.copy()
    cv2.rectangle(overlay, (left, top), (left + width, bottom), (17, 20, 25), -1)
    panel[:] = cv2.addWeighted(overlay, 0.78, panel, 0.22, 0)
    cv2.rectangle(panel, (left, top), (left + width, bottom), GRID, ui(1, 1))
    for index, (color, label) in enumerate(entries):
        y = top + ui(11) + index * ui(15)
        cv2.line(
            panel,
            (left + swatch_x, y),
            (left + swatch_x + swatch_width, y),
            color,
            ui(2, 1),
        )
        cv2.putText(
            panel,
            label,
            (left + swatch_x + swatch_width + swatch_gap, y + ui(4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            TEXT,
            ui(1, 1),
            cv2.LINE_AA,
        )


def draw_dashed_line(
    image: np.ndarray,
    first: tuple[int, int],
    second: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    x1, y1 = first
    x2, y2 = second
    distance = max(abs(x2 - x1), abs(y2 - y1))
    if distance == 0:
        return
    for start in range(0, distance, ui(10, 1)):
        end = min(start + ui(5, 1), distance)
        p1 = (int(x1 + (x2 - x1) * start / distance), int(y1 + (y2 - y1) * start / distance))
        p2 = (int(x1 + (x2 - x1) * end / distance), int(y1 + (y2 - y1) * end / distance))
        cv2.line(image, p1, p2, color, thickness, cv2.LINE_AA)


class FFmpegWriter:
    def __init__(self, path: Path, fps: float, width: int, height: int, crf: int) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg is required")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:g}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        returncode = self.process.wait()
        if returncode:
            raise RuntimeError(f"ffmpeg failed with code {returncode}")


def render_video(
    manifest_rows: list[dict[str, str]],
    reference_npz: Path,
    adapted_npz: Path,
    reference_csv: Path,
    adapted_csv: Path,
    ablated_csv: Path,
    video_root: Path,
    output_path: Path,
    report_path: Path,
    start_frame: int,
    end_frame: int,
    frame_step: int,
    output_fps: float,
    crf: int,
    range_label: str,
    gpu: str,
) -> dict[str, object]:
    if not 0 <= start_frame < end_frame <= len(manifest_rows):
        raise ValueError("invalid stream range")
    if frame_step <= 0:
        raise ValueError("frame_step must be positive")
    sampled = np.arange(start_frame, end_frame, frame_step, dtype=np.int64)
    baseline_data = load_prediction_file(reference_npz)
    adapted_data = load_prediction_file(adapted_npz)
    baseline_metrics = load_metric_file(reference_csv)
    adapted_metrics = load_metric_file(adapted_csv)
    ablated_metrics = load_metric_file(ablated_csv)
    expected = (len(manifest_rows), 29, 3)
    if baseline_data["pred_joint_cam"].shape != expected or adapted_data["pred_joint_cam"].shape != expected:
        raise ValueError("joint arrays do not cover the complete stream")

    import os
    import torch
    from utils.cfg_human_models import cfg_hm

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    smpl = cfg_hm.WRAP_SMPL_MODEL
    layer = smpl.layer["neutral"].cuda().eval()
    regressor = torch.from_numpy(smpl.smpl29_joint_regressor).float().cuda()
    skin_weights = layer.lbs_weights.detach().cpu().numpy().astype(np.float32)
    weight_sum = skin_weights.sum(axis=1)
    faces = np.asarray(layer.faces, dtype=np.int32)

    print(f"Reconstructing {len(sampled)} baseline meshes", flush=True)
    baseline_vertices, _ = reconstruct_mesh_sequence(
        baseline_data["smpl_theta"], sampled, layer, regressor
    )
    print(f"Reconstructing {len(sampled)} adapted meshes", flush=True)
    adapted_vertices, _ = reconstruct_mesh_sequence(
        adapted_data["smpl_theta"], sampled, layer, regressor
    )
    camera_distance = required_camera_distance(
        (baseline_vertices / 1000.0, adapted_vertices / 1000.0)
    )
    print(f"Shared fixed camera distance: {camera_distance:.3f} m", flush=True)
    mesh_renderer = HeatmapMeshRenderer(faces, camera_distance)
    writer = FFmpegWriter(output_path, output_fps, OUTPUT_WIDTH, OUTPUT_HEIGHT, crf)

    by_take: dict[str, list[tuple[int, int, int]]] = {}
    for output_index, stream_index in enumerate(sampled):
        row = manifest_rows[int(stream_index)]
        by_take.setdefault(row["take_name"], []).append(
            (output_index, int(stream_index), parse_frame_number(row["image_path"]))
        )

    written = 0
    try:
        for take_name in sorted(by_take):
            first_stream = by_take[take_name][0][1]
            camera = manifest_rows[first_stream]["camera"]
            video_path = video_root / take_name / "frame_aligned_videos" / f"{camera}.mp4"
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open source video: {video_path}")
            source_cursor = -1
            try:
                for output_index, stream_index, source_frame in by_take[take_name]:
                    image = None
                    while source_cursor < source_frame:
                        ok, candidate = capture.read()
                        if not ok:
                            raise RuntimeError(
                                f"source ended at {source_cursor}; needed {source_frame}"
                            )
                        source_cursor += 1
                        image = candidate
                    if image is None:
                        raise RuntimeError(f"cannot read source frame {source_frame}")

                    input_panel = np.empty((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
                    panel_header(
                        input_panel,
                        "Input video",
                        f"Ego-Exo4D UID 320 / exocentric cam03 / {take_name}",
                        MUTED,
                    )
                    fitted = fit_image(
                        image,
                        PANEL_WIDTH - ui(20),
                        PANEL_HEIGHT - ui(145),
                    )
                    input_panel[
                        ui(60) : ui(60) + fitted.shape[0],
                        ui(10) : ui(10) + fitted.shape[1],
                    ] = fitted
                    draw_progress_timeline(
                        input_panel,
                        int(stream_index),
                        len(manifest_rows),
                        range_label,
                    )

                    baseline_error29 = joint_errors(
                        baseline_data["pred_joint_cam"][stream_index],
                        baseline_data["gt_joint_cam"][stream_index],
                        baseline_data["joint_cam_valid"][stream_index].astype(bool),
                    )
                    adapted_error29 = joint_errors(
                        adapted_data["pred_joint_cam"][stream_index],
                        baseline_data["gt_joint_cam"][stream_index],
                        baseline_data["joint_cam_valid"][stream_index].astype(bool),
                    )
                    baseline_colors = color_vertices(
                        vertex_errors(baseline_error29, skin_weights, weight_sum),
                        ERROR_MAX_MM,
                    )
                    adapted_colors = color_vertices(
                        vertex_errors(adapted_error29, skin_weights, weight_sum),
                        ERROR_MAX_MM,
                    )
                    yaw_degrees = 45.0 + 12.0 * np.sin(
                        2.0 * np.pi * stream_index / (60.0 * SOURCE_FPS)
                    )
                    baseline_render, adapted_render = mesh_renderer.render_pair(
                        baseline_vertices[output_index],
                        baseline_colors,
                        adapted_vertices[output_index],
                        adapted_colors,
                        yaw_degrees,
                    )
                    adapted_panel = draw_mesh_panel(
                        adapted_render,
                        "Ours: OTTPA 3D Error Heatmap",
                        f"Hip-centered | joint-derived surface error | MPJPE {adapted_metrics['mpjpe'][stream_index]:.1f} mm",
                        GREEN,
                        True,
                    )
                    baseline_panel = draw_mesh_panel(
                        baseline_render,
                        "Baseline: w/o Continuous Adaptation 3D Error Heatmap",
                        f"Hip-centered | joint-derived surface error | MPJPE {baseline_metrics['mpjpe'][stream_index]:.1f} mm",
                        RED,
                        True,
                    )
                    chart_panel = draw_progress_chart(
                        baseline_metrics["mpjpe"],
                        adapted_metrics["mpjpe"],
                        baseline_metrics["pa_mpjpe"],
                        adapted_metrics["pa_mpjpe"],
                        ablated_metrics["mpjpe"],
                        ablated_metrics["pa_mpjpe"],
                        int(stream_index),
                    )
                    canvas = np.empty((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
                    canvas[:] = BACKGROUND
                    canvas[:PANEL_HEIGHT, :PANEL_WIDTH] = input_panel
                    canvas[:PANEL_HEIGHT, PANEL_WIDTH:] = adapted_panel
                    canvas[PANEL_HEIGHT:, :PANEL_WIDTH] = chart_panel
                    canvas[PANEL_HEIGHT:, PANEL_WIDTH:] = baseline_panel
                    writer.write(canvas)
                    written += 1
                    if written % 150 == 0:
                        print(f"rendered {written}/{len(sampled)}", flush=True)
            finally:
                capture.release()
    finally:
        writer.close()
        mesh_renderer.close()

    if written != len(sampled):
        raise RuntimeError(f"rendered {written}; expected {len(sampled)}")
    report = {
        "output": str(output_path),
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "fps": output_fps,
        "frame_count": written,
        "duration_seconds": written / output_fps,
        "start_frame": start_frame,
        "end_frame_exclusive": end_frame,
        "frame_step": frame_step,
        "range_label": range_label,
        "error_scale_mm": [0.0, ERROR_MAX_MM],
        "error_mapping": "SMPL skinning-weighted per-joint root-aligned distance",
        "camera_distance_m": camera_distance,
        "camera_centering": "fixed at root-aligned hip midpoint for both methods",
        "reference_npz": str(reference_npz),
        "adapted_npz": str(adapted_npz),
        "reference_csv": str(reference_csv),
        "adapted_csv": str(adapted_csv),
        "ablated_csv": str(ablated_csv),
        "sha256": sha256(output_path),
        "size_bytes": output_path.stat().st_size,
        "codec": "H.264/libx264",
        "crf": crf,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--reference-npz", type=Path, required=True)
    parser.add_argument("--adapted-npz", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--adapted-csv", type=Path, required=True)
    parser.add_argument("--ablated-csv", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--frame-step", type=int, default=2)
    parser.add_argument("--output-fps", type=float, default=15.0)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--range-label", default="Full evaluated stream")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    rows = []
    with args.frame_manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    end_frame = len(rows) if args.end_frame is None else args.end_frame
    render_video(
        manifest_rows=rows,
        reference_npz=args.reference_npz,
        adapted_npz=args.adapted_npz,
        reference_csv=args.reference_csv,
        adapted_csv=args.adapted_csv,
        ablated_csv=args.ablated_csv,
        video_root=args.video_root,
        output_path=args.output,
        report_path=args.report_json,
        start_frame=args.start_frame,
        end_frame=end_frame,
        frame_step=args.frame_step,
        output_fps=args.output_fps,
        crf=args.crf,
        range_label=args.range_label,
        gpu=args.gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
