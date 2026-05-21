from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True, slots=True)
class BaselineSpec:
    name: str
    root_dir: Path
    expected_entrypoint: str
    required_files: Sequence[str]
    recommended_python: str
    env_prefix: str | None
    notes: str


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_baseline_spec(name: str) -> BaselineSpec:
    root = project_root() / "third_party"
    specs = {
        "mica": BaselineSpec(
            name="mica",
            root_dir=root / "MICA",
            expected_entrypoint="demo.py",
            required_files=(
                "demo.py",
                "data/pretrained/mica.tar",
                "data/FLAME2020/generic_model.pkl",
                "data/FLAME2020/head_template.obj",
                "data/FLAME2020/landmark_embedding.npy",
            ),
            recommended_python="3.9",
            env_prefix=".conda-envs/mica",
            notes="Identity initialization baseline.",
        ),
        "deca": BaselineSpec(
            name="deca",
            root_dir=root / "DECA",
            expected_entrypoint="demos/demo_reconstruct.py",
            required_files=(
                "demos/demo_reconstruct.py",
                "data/deca_model.tar",
                "data/generic_model.pkl",
            ),
            recommended_python="3.7-3.10",
            env_prefix=".conda-envs/deca",
            notes="Single-image animatable baseline.",
        ),
    }
    try:
        return specs[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported baseline: {name}") from exc
