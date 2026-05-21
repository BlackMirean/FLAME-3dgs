from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import trimesh


def deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def add_deca_repo_to_path(deca_root: Path) -> None:
    deca_root_str = str(deca_root.resolve())
    if deca_root_str not in sys.path:
        sys.path.insert(0, deca_root_str)


def save_coarse_mesh(subject_dir: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(subject_dir / "mesh.obj")
    mesh.export(subject_dir / "mesh.ply")


def save_canonical_mesh(subject_dir: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(subject_dir / "canonical_mesh.obj")
    mesh.export(subject_dir / "canonical_mesh.ply")


def run(args: argparse.Namespace) -> None:
    add_deca_repo_to_path(args.deca_root)
    from decalib.deca import DECA
    from decalib.datasets import datasets
    from decalib.utils.config import cfg as deca_cfg

    deterministic(42)

    deca_cfg.model.use_tex = False
    deca_cfg.model.extract_tex = False
    deca_cfg.rasterizer_type = "standard"
    deca_cfg.skip_renderer = True
    deca_cfg.pretrained_modelpath = str(args.model_path)

    deca = DECA(config=deca_cfg, device=args.device)
    deca.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    testdata = datasets.TestData(
        str(args.input_dir),
        iscrop=True,
        face_detector="fan",
        detector_device=args.device,
    )
    faces = deca.flame.faces_tensor.cpu().numpy()

    with torch.no_grad():
        for index in range(len(testdata)):
            sample = testdata[index]
            images = sample["image"].to(args.device)[None, ...]
            codedict = deca.encode(images, use_detail=False)
            opdict = deca.decode(
                codedict,
                rendering=False,
                vis_lmk=False,
                return_vis=False,
                use_detail=False,
            )
            canonical_vertices, _, _ = deca.flame(
                shape_params=codedict["shape"],
                expression_params=torch.zeros_like(codedict["exp"]),
                pose_params=torch.zeros_like(codedict["pose"]),
            )

            subject_name = sample["imagename"]
            subject_dir = output_dir / subject_name
            subject_dir.mkdir(parents=True, exist_ok=True)

            vertices = opdict["verts"][0].cpu().numpy()
            canonical = canonical_vertices[0].cpu().numpy()
            save_coarse_mesh(subject_dir, vertices, faces)
            save_canonical_mesh(subject_dir, canonical, faces)

            np.save(subject_dir / "shape.npy", codedict["shape"][0].cpu().numpy())
            np.save(subject_dir / "exp.npy", codedict["exp"][0].cpu().numpy())
            np.save(subject_dir / "pose.npy", codedict["pose"][0].cpu().numpy())
            np.save(subject_dir / "cam.npy", codedict["cam"][0].cpu().numpy())
            np.save(subject_dir / "landmarks2d.npy", opdict["landmarks2d"][0].cpu().numpy())
            np.save(subject_dir / "landmarks3d.npy", opdict["landmarks3d"][0].cpu().numpy())
            np.save(subject_dir / "canonical_vertices.npy", canonical)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Custom DECA runner without renderer dependency.")
    parser.add_argument("--deca-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
