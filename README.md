# OTTPA Ego-Exo4D Case Study

### Long-Horizon Monocular 3D Human Pose Tracking via Motion-Discretized Online Test-Time Adaptation

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0%20%7C%20CUDA%2012.1-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%204090-76B900?logo=nvidia&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Ego--Exo4D-blueviolet)

This case study is based on the AAAI 2026 Main Track paper [*Robust Long-term Test-Time Adaptation for 3D Human Pose Estimation through Motion Discretization*](https://arxiv.org/abs/2511.18851) by Yilin Wen, Kechuan Dong, and Yusuke Sugano.

A complete engineering study of **OTTPA** long-duration monocular 3D human motion tracking on a real Ego-Exo4D basketball stream.

The repository contains the full pipeline: Ego-Exo4D selection, frame alignment, fisheye undistortion, LMDB construction, frozen and adapted inference, paper-defined ablations, 17-joint MPJPE / PA-MPJPE evaluation, SMPL error rendering, and RTX 4090 profiling.

All methods are evaluated on the same **10,217 frames**, divided into **64 stream blocks** aligned with the 160-frame online adaptation schedule.

---

## 60-Second 3D Demo

The demo combines model-rendered 3D error heatmaps with synchronized adaptation curves.

https://github.com/user-attachments/assets/8b83eeaf-73ed-4ced-85fa-45f39ee5ad46

[Direct MP4 link](experiments/egoexo4d_basketball_uid320_cam03/videos/comparison_3d_demo_60s.mp4)

**Layout:** Baseline 3D heatmap · Ours Full 3D heatmap · PA-MPJPE difference · MPJPE difference

**Specification:** 1920 × 1440, 15 FPS, 900 frames, exactly 60 seconds.

| Demo time | Source time | Content |
|---|---|---|
| 00:00–00:20 | 00:00.00–00:20.00 | Beginning |
| 00:20–00:40 | 03:28.00–03:48.00 | Largest sustained improvement |
| 00:40–01:00 | 05:20.57–05:40.53 | Ending |

---

## Results

All values are in millimeters. Lower is better.

| Method | Role | MPJPE | PA-MPJPE |
|---|---|---:|---:|
| Frozen `Pre-trained F` | Domain-gap context | 251.1749 | 131.2251 |
| `w/o Continuous Adaptation` | Paper reference | 114.7081 | 71.1862 |
| `w/o Motion Discretization` | Paper ablation | **111.1262** | **69.0474** |
| **Ours Full** | Complete OTTPA | 111.1338 | 69.1597 |

Relative to the paper reference, Ours Full reduces:

- MPJPE by **3.5743 mm / 3.1160%**
- PA-MPJPE by **2.0265 mm / 2.8467%**

Relative to frozen inference, Ours Full reduces:

- MPJPE by **140.0411 mm / 55.75%**
- PA-MPJPE by **62.0654 mm / 47.30%**

All methods cover frame indices `0..10216`, and all exported metrics are finite.

### Adaptation Progress

![Paper-style adaptation progress](experiments/egoexo4d_basketball_uid320_cam03/visualizations/progress_comparison.png)

- Green: `w/o Continuous Adaptation` reference.
- Red: `w/o Motion Discretization`.
- Blue: Ours Full.
- Negative values indicate lower error than the reference.

---

## Key Finding

Continuous adaptation improves over per-block reset adaptation by **3.5743 mm MPJPE** and **2.0265 mm PA-MPJPE**.

Motion discretization is effectively tied on this subset:

| Comparison | Result |
|---|---:|
| Ours Full − no motion, MPJPE | **+0.0076 mm** |
| Ours Full − no motion, PA-MPJPE | **+0.1123 mm** |

At block level, Ours Full is better on **34/64** MPJPE blocks and **28/64** PA-MPJPE blocks.

On the paper's full UID 320 recording, Ours Full is slightly better:

| Paper UID 320 | MPJPE | PA-MPJPE |
|---|---:|---:|
| w/o Motion Discretization | 124.8 | 69.2 |
| Ours Full | **124.2** | **69.0** |

A repeat run differs by `0.1224 mm` MPJPE and `0.1495 mm` PA-MPJPE, so the two methods are reported as a tie on this shorter subset.

---

## System Overview

```mermaid
flowchart LR
    A["Ego-Exo4D selected subset"] --> B["UID 320 / cam03 / takes 10-14"]
    B --> C["Undistortion + OpenPose + 3D annotations"]
    C --> D["Global 10,217-frame evaluation order"]
    D --> E["LMDB + 160-frame stream blocks"]

    E --> F["Frozen Pre-trained F"]
    E --> G["w/o Continuous Adaptation"]
    E --> H["w/o Motion Discretization"]
    E --> I["Ours Full OTTPA"]

    F --> J["17-joint MPJPE / PA-MPJPE"]
    G --> J
    H --> J
    I --> J

    J --> K["64-block error curves"]
    J --> L["3D SMPL error heatmaps"]
    J --> M["RTX 4090 latency + memory"]
```

Camera-space 3D annotations are used only for final evaluation.

---

## Method

### Frozen `Pre-trained F`

The Human3.6M-pretrained HMR ResNet-50 estimator is applied without optimization.

### `w/o Continuous Adaptation`

The model and motion codebook are reset before every 160-frame block while adaptation still occurs inside the block.

### `w/o Motion Discretization`

Continuous adaptation is retained, but anchor-motion loss and self-replay are disabled.

### Ours Full OTTPA

- ResNet-50 HMR pretrained on Human3.6M;
- MotionNet with sequence length 16 and temporal stride 2;
- three-layer residual motion codebook with 512 codes per layer;
- anchor-motion regularization;
- pretrained self-replay;
- replay-latent codebook updates;
- EMA soft reset with teacher decay `0.95`;
- continuous state across online blocks.

The configuration uses 12 cycles. The released implementation executes 13 update stages and is preserved unchanged.

---

## Data

| Item | Configuration |
|---|---|
| Dataset | Ego-Exo4D |
| Scenario | Basketball |
| Participant | UID `320` |
| Split | Train |
| Takes | `uniandes_basketball_002_10`–`_14` |
| Camera | Exocentric `cam03` |
| 2D detector | OpenPose |
| 3D supervision | Camera-space pseudo-GT |
| Evaluated frames | `10,217` |
| Evaluated duration | `340.53 s` |
| Input frame rate | 30 FPS |
| Joints | 17 |
| Blocks | 64 × up to 160 frames |
| Last block | 137 frames |

| Take | Frame interval |
|---|---|
| `_10` | `[0, 2187)` |
| `_11` | `[2, 2616)` |
| `_12` | `[0, 1116)` |
| `_13` | `[0, 1818)` |
| `_14` | `[0, 2560)` |

---

## RTX 4090 Performance

| Method | Mean block time | P95 | Latency/frame | Throughput | Peak memory |
|---|---:|---:|---:|---:|---:|
| Frozen F | 0.1481 s | 0.1542 s | 0.9281 ms | 1,077.85 FPS | 933.6 MiB |
| Ours Full | 14.6605 s | 15.8702 s | 91.8337 ms | 10.89 FPS | 3,968.2 MiB |
| w/o Continuous Adaptation | 15.3284 s | 17.3808 s | 96.0002 ms | 10.41 FPS | 3,970.0 MiB |
| w/o Motion Discretization | 15.4124 s | 17.6837 s | 96.5334 ms | 10.36 FPS | 3,968.2 MiB |

Ours Full processes a 160-frame block in approximately 15 seconds and stays below 4 GiB of allocated GPU memory.

---

## Engineering

- Exact global frame alignment across five takes.
- Identical frame coverage for all compared methods.
- Fail-closed output directories and stable run IDs.
- Checks for missing data, duplicate indices, `NaN`, and `Inf`.
- Shared-camera SMPL heatmaps with a fixed `0–500 mm` scale.
- Synchronized 64-block error curves and time cursor.

---

## Repository Structure

```text
OTTPA-EgoExo4D-CaseStudy/
├── .gitignore
├── README.md
├── configs/
│   ├── dataset_selection.yaml
│   ├── selected_stream.yaml
│   └── single_camera.yaml
├── experiments/
│   └── egoexo4d_basketball_uid320_cam03/
│       ├── results/
│       │   ├── audit/
│       │   ├── comparison/
│       │   └── metrics/
│       ├── videos/
│       │   ├── comparison_3d_demo_60s.mp4
│       │   └── comparison_3d_demo_60s.json
│       └── visualizations/
│           ├── baseline_progress.png
│           └── progress_comparison.png
├── patches/
│   ├── 0001-egoexo-selection-and-safe-outputs.patch
│   ├── 0002-adaptation-profiling.patch
│   └── 0003-paper-ablation-controls.patch
├── requirements/
│   └── rendering.txt
└── scripts/
    ├── data selection and validation
    ├── LMDB construction
    ├── frozen and adapted inference
    ├── metric export and comparison
    └── profiling and visualization
```

### Result Artifacts

- [Metrics summary](experiments/egoexo4d_basketball_uid320_cam03/results/metrics/metrics_summary.csv)
- [RTX 4090 performance](experiments/egoexo4d_basketball_uid320_cam03/results/metrics/rtx4090_performance.csv)
- [Joint error statistics](experiments/egoexo4d_basketball_uid320_cam03/results/metrics/joint_error_statistics.json)
- [64-block ablation data](experiments/egoexo4d_basketball_uid320_cam03/results/comparison/ablation_blocks.csv)
- [Full ablation summary](experiments/egoexo4d_basketball_uid320_cam03/results/comparison/ablation_summary.json)
- [Frozen-vs-adapted comparison](experiments/egoexo4d_basketball_uid320_cam03/results/comparison/adaptation_comparison.json)
- [Paper-reference statistics](experiments/egoexo4d_basketball_uid320_cam03/results/comparison/reference_statistics.json)
- [Reproducibility check](experiments/egoexo4d_basketball_uid320_cam03/results/audit/reproducibility.json)

---

## Quick Start

### Prerequisites

- NVIDIA GPU;
- Python 3.10;
- micromamba or conda;
- licensed Ego-Exo4D, SMPL, and OTTPA model assets;
- at least 10 GiB of free data-disk space.

### 1. Clone

```bash
git clone https://github.com/zihao-wen/OTTPA-EgoExo4D-CaseStudy.git
cd OTTPA-EgoExo4D-CaseStudy

git clone https://github.com/ut-vision/OTTPA.git vendor/OTTPA
git -C vendor/OTTPA checkout f1655073857299c1519acb74a48fab0e53923667

for patch in "$PWD"/patches/*.patch; do
  git -C vendor/OTTPA apply "$patch"
done
```

### 2. Environment

```bash
micromamba create -y \
  -p envs/ottpa \
  -f vendor/OTTPA/environment.yml

# Equivalent conda command:
# conda env create -p envs/ottpa -f vendor/OTTPA/environment.yml

export PATH="$PWD/envs/ottpa/bin:$PATH"
python -m pip install -r requirements/rendering.txt
```

### 3. Model Assets

```text
assets/
├── human_models/
│   ├── J_regressor_h36m_smpl.npy
│   ├── smpl_mean_params.npz
│   └── smpl/
│       ├── SMPL_FEMALE.pkl
│       ├── SMPL_MALE.pkl
│       └── SMPL_NEUTRAL.pkl
├── pose_prior/
│   └── gmm_08.pkl
└── pretrained_models/
    ├── hmr_basemodel.pt
    ├── motionnet.pth
    └── motionnet_stats/
        ├── mean.pt
        └── std.pt
```

```bash
python scripts/check_assets.py --asset-root assets
```

### 4. Data Layout

```text
data/EgoExo/
├── takes.json
├── annotations/ego_pose/
├── misc/
│   ├── openpose/
│   └── washed_trainval.txt
└── takes/
    └── <selected take root>/
        ├── frame_aligned_videos/
        └── trajectory/gopro_calibs.csv
```

```bash
python scripts/check_dataset_access.py \
  --data-root data/EgoExo \
  --detector openpose

python scripts/validate_selection.py \
  configs/dataset_selection.yaml
```

### 5. LMDB

```bash
python vendor/OTTPA/convert_to_lmdb.py \
  --cfg configs/selected_stream.yaml \
  --participant_uid 320

python scripts/build_lmdb_parallel.py \
  --images-root data/EgoExo/lmdb/undistorted_images \
  --component-root cache/lmdb_components/uid320_cam03 \
  --output-lmdb data/EgoExo/lmdb/lmdb_320 \
  --camera cam03 \
  --workers 5 \
  --report-json outputs/lmdb-build.json

python scripts/check_lmdb_batch.py \
  --config configs/selected_stream.yaml \
  --output-json outputs/lmdb-batch-smoke.json
```

### 6. Inference

Frozen baseline:

```bash
OTTPA_RUN_ID=baseline-uid320-cam03 \
python scripts/run_frozen_baseline.py \
  --gpu 0 \
  --cfg configs/selected_stream.yaml \
  --participant_uid 320
```

Full OTTPA:

```bash
OTTPA_RUN_ID=ottpa-uid320-cam03 \
python vendor/OTTPA/adapt.py \
  --gpu 0 \
  --cfg configs/selected_stream.yaml \
  --participant_uid 320
```

Per-block reset:

```bash
OTTPA_RESET_EACH_BLOCK=1 \
OTTPA_RUN_ID=ottpa-reset-uid320-cam03 \
python vendor/OTTPA/adapt.py \
  --gpu 0 \
  --cfg configs/selected_stream.yaml \
  --participant_uid 320
```

No motion discretization:

```bash
OTTPA_DISABLE_MOTION_DISCRETIZATION=1 \
OTTPA_RUN_ID=ottpa-no-md-uid320-cam03 \
python vendor/OTTPA/adapt.py \
  --gpu 0 \
  --cfg configs/selected_stream.yaml \
  --participant_uid 320
```

### 7. Compare

```bash
RESULT_DIR=experiments/egoexo4d_basketball_uid320_cam03

python scripts/compare_three_methods.py \
  <reference-metrics.csv> \
  <no-motion-metrics.csv> \
  <ours-metrics.csv> \
  --output-json "$RESULT_DIR/results/comparison/ablation_summary.json" \
  --output-blocks "$RESULT_DIR/results/comparison/ablation_blocks.csv"

python scripts/plot_progress_comparison.py \
  <reference-metrics.csv> \
  <no-motion-metrics.csv> \
  <ours-metrics.csv> \
  --output-png "$RESULT_DIR/visualizations/progress_comparison.png"
```

### 8. Render

```bash
RESULT_DIR=experiments/egoexo4d_basketball_uid320_cam03

python scripts/render_result_video.py \
  --reference-npz <reference-predictions.npz> \
  --adapted-npz <adapted-predictions.npz> \
  --reference-csv <reference-metrics.csv> \
  --adapted-csv <adapted-metrics.csv> \
  --no-motion-csv <no-motion-metrics.csv> \
  --output "$RESULT_DIR/videos/comparison_3d_demo_60s.mp4" \
  --report-json "$RESULT_DIR/videos/comparison_3d_demo_60s.json" \
  --frame-step 2 \
  --output-fps 15 \
  --gpu 0
```

---

## Limitations

- Single participant, one camera, five selected takes.
- Evaluation uses 17 body joints.
- Ego-Exo4D does not provide per-vertex mesh annotations, so MPVPE is not reported.
- Online adaptive trajectories are stochastic.

---

## References & Acknowledgements

This project builds upon the following research works and open-source foundations:

- **OTTPA:** Y. Wen, K. Dong, and Y. Sugano, *"Robust Long-term Test-Time Adaptation for 3D Human Pose Estimation through Motion Discretization"*, AAAI Conference on Artificial Intelligence (AAAI), Main Track, 2026 (`arXiv:2511.18851`).
- **Ego-Exo4D:** K. Grauman et al., *"Ego-Exo4D: Understanding Skilled Human Activity from First- and Third-Person Perspectives"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 19383–19400, 2024.
- **SMPL:** M. Loper, N. Mahmood, J. Romero, G. Pons-Moll, and M. J. Black, *"SMPL: A Skinned Multi-Person Linear Model"*, ACM Transactions on Graphics (TOG), Vol. 34, No. 6, Article 248, 2015.
- **HMR:** A. Kanazawa, M. J. Black, D. W. Jacobs, and J. Malik, *"End-to-End Recovery of Human Shape and Pose"*, IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 7122–7131, 2018.
- **OpenPose:** Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei, and Y. Sheikh, *"OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields"*, IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), Vol. 43, No. 1, pp. 172–186, 2021.
- **COCO:** T.-Y. Lin et al., *"Microsoft COCO: Common Objects in Context"*, European Conference on Computer Vision (ECCV), pp. 740–755, 2014.
- **CycleAdapt:** H. Nam, D. S. Jung, Y. Oh, and K. M. Lee, *"Cyclic Test-Time Adaptation on Monocular Video for 3D Human Mesh Reconstruction"*, IEEE/CVF International Conference on Computer Vision (ICCV), pp. 14829–14839, 2023.
- **VQ-VAE:** A. van den Oord, O. Vinyals, and K. Kavukcuoglu, *"Neural Discrete Representation Learning"*, Advances in Neural Information Processing Systems (NeurIPS), 2017.
- **Human3.6M:** C. Ionescu, D. Papava, V. Olaru, and C. Sminchisescu, *"Human3.6M: Large Scale Datasets and Predictive Methods for 3D Human Sensing in Natural Environments"*, IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), Vol. 36, No. 7, pp. 1325–1339, 2014.
- **Official OTTPA implementation:** [ut-vision/OTTPA](https://github.com/ut-vision/OTTPA), pinned at commit `f1655073857299c1519acb74a48fab0e53923667`.
