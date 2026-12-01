#!/usr/bin/env python3
"""Load the licensed checkpoints and run synthetic GPU forward checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OTTPA_ROOT = PROJECT_ROOT / "vendor" / "OTTPA"
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(OTTPA_ROOT))
os.chdir(PROJECT_ROOT)

from check_assets import check_assets  # noqa: E402


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(int(size) for size in value.shape)


def run_smoke_test(gpu: int, asset_root: Path) -> dict[str, Any]:
    """Load both checkpoints and verify one finite synthetic forward pass."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    import torch

    from core.base import prepare_network
    from utils.cfg import cfg
    from utils.cfg_human_models import cfg_hm

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the model-asset smoke test")

    checkpoint_paths = (
        asset_root / "pretrained_models" / "hmr_basemodel.pt",
        asset_root / "pretrained_models" / "motionnet.pth",
    )
    missing = [str(path) for path in checkpoint_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required checkpoints are missing: {missing}")

    model, checkpoint_bundle = prepare_network(
        tuple(str(path) for path in checkpoint_paths)
    )
    if not isinstance(checkpoint_bundle, tuple) or len(checkpoint_bundle) != 2:
        raise RuntimeError("expected separate HMR and MotionNet checkpoints")

    model.set_teacher_and_pretrained(
        set_pretrained=True,
        set_teacher=True,
    )
    model = model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        image = torch.zeros(
            (1, 3, *cfg.HMR.input_img_shape),
            device="cuda",
            dtype=torch.float32,
        )
        hmr_output = model({"img": image}, mode="hmr")

        expected_shapes = {
            "pose": (1, 72),
            "shape": (1, 10),
            "mesh_cam": (1, 6890, 3),
        }
        for key, expected in expected_shapes.items():
            actual = _shape(hmr_output[key])
            if actual != expected:
                raise RuntimeError(f"HMR {key} shape {actual} != {expected}")
            if not torch.isfinite(hmr_output[key]).all():
                raise FloatingPointError(f"HMR {key} contains non-finite values")

        token_count = cfg.MNET.seq_len // (
            cfg.MNET.stride_t ** cfg.MNET.down_t
        )
        code_index = torch.zeros(
            (1, token_count, cfg.MNET.num_quantizers),
            dtype=torch.long,
            device="cuda",
        )
        motion_mask = torch.ones(
            (1, cfg.MNET.seq_len),
            dtype=torch.float32,
            device="cuda",
        )
        motion_input = torch.zeros(
            (1, cfg.MNET.seq_len, 199),
            dtype=torch.float32,
            device="cuda",
        )
        motion_output = model(
            motion_input,
            mode="mnet",
            mask=motion_mask,
            codebook_to_use=["student"],
            code_idx=code_index,
        )
        decoded = motion_output["decoder_out"]
        if _shape(decoded)[-2:] != (cfg.MNET.seq_len, 199):
            raise RuntimeError(
                f"MotionNet decoder tail {_shape(decoded)[-2:]} is invalid"
            )
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("MotionNet output contains non-finite values")

    smpl = cfg_hm.WRAP_SMPL_MODEL
    if tuple(smpl.face.shape) != (13776, 3):
        raise RuntimeError(f"unexpected SMPL faces: {smpl.face.shape}")
    if smpl.smpl29_joint_regressor.shape != (29, 6890):
        raise RuntimeError(
            "unexpected SMPL 29-joint regressor shape: "
            f"{smpl.smpl29_joint_regressor.shape}"
        )

    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
    return {
        "valid": True,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_bundle": "hmr+motionnet",
        "hmr": {
            "pose_shape": list(_shape(hmr_output["pose"])),
            "shape_shape": list(_shape(hmr_output["shape"])),
            "mesh_shape": list(_shape(hmr_output["mesh_cam"])),
            "joint_shape": list(_shape(hmr_output["joint_cam"])),
        },
        "motionnet": {
            "input_shape": list(_shape(motion_input)),
            "token_count": token_count,
            "decoder_shape": list(_shape(decoded)),
            "retrieval_code_shape": list(_shape(code_index)),
        },
        "smpl": {
            "faces": list(smpl.face.shape),
            "vertex_count": 6890,
            "joint_regressor_shape": list(smpl.smpl29_joint_regressor.shape),
        },
        "peak_memory_mb": float(peak_memory_mb),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate the licensed model assets without dataset inputs."
    )
    parser.add_argument("--asset-root", type=Path, default=PROJECT_ROOT / "assets")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    asset_report = check_assets(args.asset_root)
    if not asset_report["valid"]:
        raise SystemExit(
            "required model assets are incomplete: "
            f"missing={asset_report['missing']} empty={asset_report['empty']}"
        )

    report = run_smoke_test(args.gpu, args.asset_root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
