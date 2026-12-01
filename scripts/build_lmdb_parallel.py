#!/usr/bin/env python3
"""Build the selected-image LMDB with parallel per-take WebP compression."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import uuid
from pathlib import Path

import lmdb
import zstandard as zstd
from PIL import Image


MINIMUM_MAP_SIZE = 64 * 1024 * 1024
MAP_SIZE_HEADROOM = 1.25


def discover_sequences(images_root: Path, camera: str) -> list[tuple[str, Path, Path]]:
    sequences = []
    for take_dir in sorted(path for path in images_root.iterdir() if path.is_dir()):
        image_dir = take_dir / camera
        if image_dir.is_dir() and any(image_dir.glob("*.jpg")):
            sequences.append((f"{take_dir.name}_{camera}", take_dir.name, image_dir))
    if not sequences:
        raise ValueError(f"no {camera} image sequences found under {images_root}")
    return sequences


def estimate_map_size(sequences: list[tuple[str, str, Path]]) -> int:
    """Return an address-space reservation sized from source image bytes."""
    source_bytes = sum(
        path.stat().st_size
        for _, _, image_dir in sequences
        for path in image_dir.glob("*.jpg")
    )
    return max(MINIMUM_MAP_SIZE, int(source_bytes * MAP_SIZE_HEADROOM))


def compress_sequence(
    sequence: tuple[str, str, Path],
    component_root: Path,
) -> dict[str, object]:
    tag, _, image_dir = sequence
    output_dir = component_root / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    compressor = zstd.ZstdCompressor(level=10)
    compressed = 0
    skipped = 0
    output_bytes = 0
    for image_path in sorted(image_dir.glob("*.jpg")):
        destination = output_dir / f"{image_path.stem}.zst"
        if destination.is_file():
            skipped += 1
            output_bytes += destination.stat().st_size
            continue
        with Image.open(image_path) as image:
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="WEBP", quality=80)
        data = compressor.compress(buffer.getvalue())
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.part"
        )
        try:
            temporary.write_bytes(data)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        compressed += 1
        output_bytes += len(data)
    return {
        "tag": tag,
        "images": len(list(image_dir.glob("*.jpg"))),
        "compressed": compressed,
        "skipped": skipped,
        "bytes": output_bytes,
        "component_dir": str(output_dir),
    }


def write_lmdb(
    sequences: list[tuple[str, str, Path]],
    component_root: Path,
    output: Path,
    map_size: int,
) -> list[dict[str, object]]:
    env = lmdb.open(str(output), map_size=map_size, max_dbs=5000)
    report = []
    try:
        for tag, _, _ in sequences:
            component_dir = component_root / tag
            subdb = env.open_db(tag.encode("ascii"))
            count = 0
            with env.begin(db=subdb, write=True) as transaction:
                for path in sorted(component_dir.glob("*.zst")):
                    transaction.put(path.stem.encode("ascii"), path.read_bytes())
                    count += 1
            report.append({"tag": tag, "keys": count})
    finally:
        env.close()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compress selected JPEG frames to WebP/zstd in parallel and build LMDB."
    )
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--component-root", type=Path, required=True)
    parser.add_argument("--output-lmdb", type=Path, required=True)
    parser.add_argument("--camera", default="cam03")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-json", type=Path, required=True)
    args = parser.parse_args()

    if args.output_lmdb.exists():
        raise FileExistsError(args.output_lmdb)
    sequences = discover_sequences(args.images_root, args.camera)
    compression = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, len(sequences))
    ) as pool:
        futures = [
            pool.submit(compress_sequence, sequence, args.component_root)
            for sequence in sequences
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            compression.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)

    args.output_lmdb.parent.mkdir(parents=True, exist_ok=True)
    map_size = estimate_map_size(sequences)
    database_report = write_lmdb(
        sequences,
        args.component_root,
        args.output_lmdb,
        map_size,
    )
    report = {
        "valid": all(
            entry["images"] == entry["compressed"] + entry["skipped"]
            for entry in compression
        ),
        "camera": args.camera,
        "sequences": sorted(compression, key=lambda entry: entry["tag"]),
        "lmdb": database_report,
        "map_size_bytes": map_size,
        "output_lmdb": str(args.output_lmdb),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
