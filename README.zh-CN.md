# FLAME-3dgs

从单张或多张 2D 人脸图片重建 3D head mesh 的研究型原型项目。

[English README](README.md)

> 当前状态：已归档的研究原型。项目能跑通完整 pipeline，也适合以后复盘多模型 3D 人脸重建方案，但最终相似度和精度没有达到生产级要求。虽然仓库名里有 `3dgs`，当前实现主体是基于 FLAME 的 mesh reconstruction，不是完整的 3D Gaussian Splatting 系统。

## 项目概览

FLAME-3dgs 将多个开源 3D 人脸重建方法和自研优化模块组合成一条可运行链路：

- **MICA**：估计偏 identity 的 canonical head shape。
- **DECA**：估计每张图片的 expression、pose、camera 和粗 mesh。
- **Pixel3DMM**：在 `v2` 中提供 dense UV 和 normal 先验。
- **Fusion**：把 MICA 和 DECA 的输出加权融合成统一 canonical 初稿。
- **Refinement**：在 FLAME 参数空间里优化共享 shape，以及每个 view 独立的 expression、pose、camera。
- **Enhancement**：在 refined mesh 上做保守、平滑、法线方向的几何残差增强。

这个仓库最有价值的部分是工程 pipeline：baseline 适配、环境脚本、manifest 预处理、多视角融合、FLAME 参数优化，以及已经整理好的实验结论。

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

## 项目结构

```text
FLAME-3dgs/
├── configs/                 # 预处理和报告配置
├── data/
│   ├── raw/                 # 本地输入图片，git 忽略
│   ├── interim/             # 临时数据，git 忽略
│   └── processed/           # 生成的 manifest 和图片副本，git 忽略
├── docs/                    # 中文技术归档和快速重启说明
├── scripts/                 # 环境、baseline、demo、全流程脚本
├── src/
│   ├── baselines/           # MICA、DECA、Pixel3DMM 适配代码
│   ├── evaluation/          # 轻量实验报告
│   ├── fitting/             # fusion、refinement、enhancement
│   ├── preprocess/          # 输入发现、manifest、mask、landmark
│   └── utils/               # 通用 I/O 工具
├── archives/                # 本地历史归档；见 archives/README.md
├── third_party/             # 外部仓库，git 忽略
├── outputs/                 # 实验输出，git 忽略
├── pyproject.toml
└── README.md
```

## 快速开始

所有命令都在项目根目录执行：

```bash
cd /home/tzz/opt/FLAME-3dgs
```

准备 Miniforge、第三方仓库和独立环境：

```bash
bash scripts/setup_miniforge.sh
bash scripts/clone_third_party.sh
bash scripts/setup_mica_env.sh
bash scripts/setup_deca_env.sh
bash scripts/setup_p3dmm_env.sh
```

恢复模型资产。MICA 和 DECA 可以尝试用脚本准备：

```bash
bash scripts/setup_mica_assets.sh
bash scripts/setup_deca_assets.sh
```

Pixel3DMM 权重和 assets 需要按其官方仓库说明手动准备。项目默认需要：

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

放入输入图片：

```text
data/raw/<subject_id>/<image_001>.jpg
data/raw/<subject_id>/<image_002>.jpg
```

预处理并运行推荐的 `v2`：

```bash
bash scripts/run_preprocess.sh
HEADMESH_DEVICE=cuda bash scripts/run_full_pipeline.sh <subject_id> v2
```

如果不确定是否有可用 GPU，可以省略 `HEADMESH_DEVICE`，或设置为 `HEADMESH_DEVICE=auto`。

## 分步骤运行

```bash
bash scripts/run_preprocess.sh
bash scripts/run_baseline.sh mica <subject_id>
bash scripts/run_baseline.sh deca <subject_id>
bash scripts/run_fusion.sh <subject_id>
bash scripts/run_refine.sh <subject_id>
bash scripts/run_enhance.sh <subject_id>
```

单独生成 Pixel3DMM dense priors：

```bash
HEADMESH_DEVICE=cuda bash scripts/run_pixel3dmm.sh <subject_id> uv_map,normals
```

也可以直接调用 CLI：

```bash
python3 -m src.cli preprocess \
  --input-dir data/raw \
  --output-dir data/processed \
  --config configs/preprocess/default.json
```

## 版本说明

| 版本 | 命令 | 说明 |
| --- | --- | --- |
| `baseline` / `v0` | `bash scripts/run_full_pipeline.sh <subject_id> v0` | 稳定基线：MICA + DECA + Fusion + Refinement + Enhancement。 |
| `v1` | `bash scripts/run_full_pipeline.sh <subject_id> v1` | 加入较强的 contour/silhouette 观测，适合复盘，不建议作为主结果，因为容易拉偏 3D shape。 |
| `v2` | `bash scripts/run_full_pipeline.sh <subject_id> v2` | 推荐归档版本：以 `v0` 稳定主干为底，加入 Pixel3DMM UV/normal priors 和弱 silhouette。 |

## 输出位置

主要输出文件：

```text
outputs/experiments/fusion/<subject_id>/fused_mesh.obj
outputs/experiments/refinement/<subject_id>/refined_mesh.obj
outputs/experiments/refinement_v2/<subject_id>/refined_mesh.obj
outputs/experiments/enhancement/<subject_id>/enhanced_mesh.obj
outputs/experiments/enhancement_v2/<subject_id>/enhanced_mesh.obj
```

归档版 `v2` 默认看：

```text
outputs/experiments/enhancement_v2/<subject_id>/enhanced_mesh.obj
```

## 精度复盘

这个项目停止继续投入的原因是：输出精度和人脸相似度没有达到预期。

主要结论：

- FLAME 拓扑稳定、方便优化，但 identity/detail 表达能力有限。
- 强 2D silhouette loss 可能让投影轮廓更贴，但会把 3D 脸型拉怪。
- Pixel3DMM UV 和 normal priors 能补充稠密几何信号，但不足以彻底解决高保真相似度。
- 如果未来目标仍然是高精度，应考虑更强表示或监督，例如 scan-based fitting、可微渲染、更细区域权重、neural implicit、3D Gaussian / NeRF 等方向。

## GitHub 上传注意

仓库已经把隐私数据和大文件设为本地资产：

- `data/raw/`、`data/interim/`、`data/processed/`
- `outputs/`
- `archives/results/`
- `third_party/`
- `.tools/`、`.conda-envs/`、`.runtime/`
- 模型权重、mesh、numpy 数组、汇报文档

上传前建议检查：

```bash
git status --short
git status --ignored --short
```

我检查时发现当前本地 `.git` 目录是空的，所以如果 Git 仍提示这不是仓库，可以重新初始化。如果一个空的旧 `.git` 目录阻止 `git init`，只在确认它确实为空时先删除这个空目录：

```bash
rmdir .git
git init
git add README.md README.zh-CN.md .gitignore pyproject.toml configs docs scripts src archives/README.md data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep outputs/.gitkeep third_party/.gitkeep
git status --short
```

## 第三方项目

本项目依赖以下外部研究代码和资产：

- [MICA](https://github.com/Zielon/MICA)
- [DECA](https://github.com/yfeng95/DECA)
- [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm)
- FLAME 模型资产

这些仓库、权重和资产不会放进本仓库。请按各自项目的 license 和下载规则处理。

## 后续路线

如果以后继续做，优先建议：

- 做一个 `v0 / v2` 结果对比页面或脚本。
- 把当前 landmark-outline silhouette 升级为可微渲染 silhouette。
- 加鼻梁、下颌、面颊、眼口等区域权重。
- 如果有真实 3D scan，再做定量评测。
- 如果仍然追求高相似度，考虑跳出纯 FLAME 参数优化。

## License

目前还没有选择项目 license。公开仓库前，如果希望别人能复用代码，建议补一个明确的 license。
