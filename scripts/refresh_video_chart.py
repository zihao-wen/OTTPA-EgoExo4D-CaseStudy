#!/usr/bin/env python3
"""Replace a comparison video's lower-left chart without rerendering 3D."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from render_heatmap_quad import (  # noqa: E402
    PANEL_HEIGHT,
    PANEL_WIDTH,
    UI_SCALE,
    FFmpegWriter,
    draw_progress_chart,
    load_metric_file,
    put_text_fit,
    sha256,
    ui,
)


def redraw_header(
    image: np.ndarray,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
) -> None:
    cv2.rectangle(
        image,
        (0, 0),
        (image.shape[1] - 1, ui(54)),
        (27, 31, 38),
        -1,
    )
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, ui(4)), accent, -1)
    put_text_fit(
        image,
        title,
        (ui(16), ui(28)),
        image.shape[1] - ui(32),
        0.68 * UI_SCALE,
        (240, 243, 246),
        ui(2, 1),
    )
    put_text_fit(
        image,
        subtitle,
        (ui(16), ui(50)),
        image.shape[1] - ui(32),
        0.46 * UI_SCALE,
        (166, 174, 184),
        ui(1, 1),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--adapted-csv", type=Path, required=True)
    parser.add_argument("--ablated-csv", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--frame-step", type=int, required=True)
    parser.add_argument("--crf", type=int, default=22)
    args = parser.parse_args()

    reference = load_metric_file(args.reference_csv)
    adapted = load_metric_file(args.adapted_csv)
    ablated = load_metric_file(args.ablated_csv)
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open input video: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    if (width, height) != (PANEL_WIDTH * 2, PANEL_HEIGHT * 2):
        raise ValueError(f"unexpected input dimensions: {width}x{height}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFmpegWriter(args.output, fps, width, height, args.crf)
    written = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            stream_index = args.start_frame + written * args.frame_step
            if stream_index >= len(adapted["mpjpe"]):
                raise ValueError(f"stream index out of range: {stream_index}")
            frame[PANEL_HEIGHT:, :PANEL_WIDTH] = draw_progress_chart(
                reference["mpjpe"],
                adapted["mpjpe"],
                reference["pa_mpjpe"],
                adapted["pa_mpjpe"],
                ablated["mpjpe"],
                ablated["pa_mpjpe"],
                stream_index,
            )
            redraw_header(
                frame[:PANEL_HEIGHT, PANEL_WIDTH:],
                "Ours: OTTPA 3D Error Heatmap",
                f"Hip-centered | joint-derived surface error | MPJPE {adapted['mpjpe'][stream_index]:.1f} mm",
                (70, 210, 70),
            )
            redraw_header(
                frame[PANEL_HEIGHT:, PANEL_WIDTH:],
                "Baseline: w/o Continuous Adaptation 3D Error Heatmap",
                f"Hip-centered | joint-derived surface error | MPJPE {reference['mpjpe'][stream_index]:.1f} mm",
                (75, 75, 235),
            )
            writer.write(frame)
            written += 1
    finally:
        capture.release()
        writer.close()

    if written != expected_frames:
        raise RuntimeError(f"decoded {written}; expected {expected_frames}")
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": written,
        "duration_seconds": written / fps,
        "start_frame": args.start_frame,
        "frame_step": args.frame_step,
        "sha256": sha256(args.output),
        "size_bytes": args.output.stat().st_size,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
