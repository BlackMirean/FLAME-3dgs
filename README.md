# FLAME-3dgs

Research prototype for reconstructing a 3D head mesh from one or more 2D face images.

[中文 README](README.zh-CN.md)

> Current status: archived research prototype. The pipeline runs and is useful for studying multi-model 3D face reconstruction, but the final similarity/precision was not high enough for production use. Despite the repository name, the current implementation is FLAME-based mesh reconstruction rather than a full 3D Gaussian Splatting system.

## Overview

FLAME-3dgs combines several existing 3D face reconstruction systems with project-specific fusion and optimization code:

- **MICA** estimates an identity-oriented canonical head shape.
- **DECA** estimates per-image expression, pose, camera, and coarse meshes.
- **Pixel3DMM** can provide dense UV and normal priors for the stronger `v2` path.
- **Fusion** builds a weighted canonical mesh from MICA and DECA outputs.
- **Refinement** optimizes shared FLAME shape plus per-view expression, pose, and camera parameters.
- **Enhancement** adds a conservative, smoothed normal-direction geometry residual.

The main value of this repository is the engineering pipeline: baseline adapters, environment scripts, manifest-based preprocessing, multi-view fusion, FLAME-space refinement, and documented experiment conclusions.

## Pipeline

```mermaid
flowchart LR
    A[Raw face images] --> B[Preprocess manifests]
    B --> C[MICA identity baseline]
    B --> D[DECA per-view baseline]
    C --> E[Fusion]
    D --> E
    E --> F[FLAME refinement]
    C --> F
    D --> F
    B --> G[Pixel3DMM uv/normals]
    G --> F
    F --> H[Geometry enhancement]
    H --> I[Final mesh]
```

## Repository Layout

```text
FLAME-3dgs/
├── configs/                 # JSON defaults for preprocessing and reports
├── data/
│   ├── raw/                 # local input images, ignored by git
│   ├── interim/             # temporary data, ignored by git
│   └── processed/           # generated manifests and copied images, ignored by git
├── docs/                    # Chinese technical archive and restart notes
├── scripts/                 # setup, baseline, demo, and pipeline entrypoints
├── src/
│   ├── baselines/           # MICA, DECA, and Pixel3DMM adapters
│   ├── evaluation/          # lightweight experiment report builder
│   ├── fitting/             # fusion, refinement, and enhancement
│   ├── preprocess/          # input discovery, manifests, masks, landmarks
│   └── utils/               # shared I/O helpers
├── archives/                # local-only historical artifacts; see archives/README.md
├── third_party/             # cloned external repositories, ignored by git
├── outputs/                 # generated experiment outputs, ignored by git
├── pyproject.toml
└── README.md
```

## Quick Start

Run commands from the repository root.

```bash
cd /home/tzz/opt/FLAME-3dgs
```

Prepare Miniforge, third-party repositories, and per-project environments:

```bash
bash scripts/setup_miniforge.sh
bash scripts/clone_third_party.sh
bash scripts/setup_mica_env.sh
bash scripts/setup_deca_env.sh
bash scripts/setup_p3dmm_env.sh
```

Restore required model assets. MICA and DECA assets can be prepared with:

```bash
bash scripts/setup_mica_assets.sh
bash scripts/setup_deca_assets.sh
```

Pixel3DMM weights and assets must be restored according to the Pixel3DMM repository instructions. The pipeline expects:

```text
third_party/MICA/data/FLAME2020/generic_model.pkl
third_party/MICA/data/FLAME2020/head_template.obj
third_party/MICA/data/FLAME2020/landmark_embedding.npy
third_party/MICA/data/pretrained/mica.tar
third_party/DECA/data/generic_model.pkl
third_party/DECA/data/deca_model.tar
third_party/Pixel3DMM/pretrained_weights/uv.ckpt
third_party/Pixel3DMM/pretrained_weights/normals.ckpt
third_party/Pixel3DMM/assets/
```

Add input images:

```text
data/raw/<subject_id>/<image_001>.jpg
data/raw/<subject_id>/<image_002>.jpg
```

Preprocess and run the recommended `v2` pipeline:

```bash
bash scripts/run_preprocess.sh
HEADMESH_DEVICE=cuda bash scripts/run_full_pipeline.sh <subject_id> v2
```

Use `HEADMESH_DEVICE=auto` or omit it if you want the scripts to fall back to CPU when CUDA is unavailable.

## Running Individual Steps

```bash
bash scripts/run_preprocess.sh
bash scripts/run_baseline.sh mica <subject_id>
bash scripts/run_baseline.sh deca <subject_id>
bash scripts/run_fusion.sh <subject_id>
bash scripts/run_refine.sh <subject_id>
bash scripts/run_enhance.sh <subject_id>
```

Pixel3DMM priors can be generated separately:

```bash
HEADMESH_DEVICE=cuda bash scripts/run_pixel3dmm.sh <subject_id> uv_map,normals
```

The CLI can also be called directly:

```bash
python3 -m src.cli preprocess \
  --input-dir data/raw \
  --output-dir data/processed \
  --config configs/preprocess/default.json
```

## Experiment Variants

| Variant | Command | Description |
| --- | --- | --- |
| `baseline` / `v0` | `bash scripts/run_full_pipeline.sh <subject_id> v0` | Stable MICA + DECA + Fusion + Refinement + Enhancement path. |
| `v1` | `bash scripts/run_full_pipeline.sh <subject_id> v1` | Adds stronger image contour/silhouette observations. Useful for analysis, but not recommended as the main result because it can pull 3D shape off target. |
| `v2` | `bash scripts/run_full_pipeline.sh <subject_id> v2` | Recommended archived path: stable `v0` base plus Pixel3DMM UV/normal priors and weak silhouette support. |

## Outputs

The main generated files are:

```text
outputs/experiments/fusion/<subject_id>/fused_mesh.obj
outputs/experiments/refinement/<subject_id>/refined_mesh.obj
outputs/experiments/refinement_v2/<subject_id>/refined_mesh.obj
outputs/experiments/enhancement/<subject_id>/enhanced_mesh.obj
outputs/experiments/enhancement_v2/<subject_id>/enhanced_mesh.obj
```

Use `enhancement_v2/<subject_id>/enhanced_mesh.obj` as the default final result for the archived `v2` path.

## Accuracy Notes

This project was stopped because the output precision was too low for the desired use case. The main findings were:

- FLAME topology is stable and convenient, but its identity/detail capacity is limited.
- Strong 2D silhouette losses can improve projected contours while harming 3D face shape.
- Pixel3DMM UV and normal priors add useful dense signals, but they do not fully solve high-fidelity similarity.
- Future high-precision work should consider stronger representations or supervision, such as scan-based fitting, differentiable rendering with better region weighting, neural implicit methods, or 3D Gaussian / NeRF-style representations.

## GitHub Upload Hygiene

This repository is configured so that private and heavy assets stay local:

- `data/raw/`, `data/interim/`, `data/processed/`
- `outputs/`
- `archives/results/`
- `third_party/`
- `.tools/`, `.conda-envs/`, `.runtime/`
- model weights, meshes, numpy arrays, and report documents

Before publishing, verify what Git will include:

```bash
git status --short
git status --ignored --short
```

The current local `.git` directory was empty during cleanup. If Git still reports that this is not a repository, initialize it before uploading. If a stale empty `.git` directory blocks `git init`, remove only that empty directory first:

```bash
rmdir .git
git init
git add README.md README.zh-CN.md .gitignore pyproject.toml configs docs scripts src archives/README.md data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep outputs/.gitkeep third_party/.gitkeep
git status --short
```

## Third-Party Credits

This project depends on external research code and model assets:

- [MICA](https://github.com/Zielon/MICA)
- [DECA](https://github.com/yfeng95/DECA)
- [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm)
- FLAME model assets, subject to their own license and access terms

Those repositories, weights, and assets are not vendored here. Follow each upstream project license and download process.

## Roadmap

If this project is resumed later, the most useful next steps are:

- Build a visual comparison dashboard for `v0` and `v2` outputs.
- Replace landmark-outline silhouette with differentiable rendered silhouette.
- Add region-specific weights for nose, jaw, cheeks, eyes, and mouth.
- Add quantitative evaluation against real 3D scans if data becomes available.
- Revisit the representation if high-fidelity identity similarity remains the goal.

## License

No project license has been selected yet. Add a license before making the repository public if others should be allowed to reuse the code.
