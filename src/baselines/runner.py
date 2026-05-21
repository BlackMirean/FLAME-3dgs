from __future__ import annotations

import os
import sys
import shlex
import subprocess
from pathlib import Path

from src.baselines.registry import get_baseline_spec, project_root
from src.utils.io import ensure_dir, write_json


def _images_dir_for_subject(subject_dir: Path) -> Path:
    images_dir = subject_dir / "images"
    if images_dir.exists():
        return images_dir
    return subject_dir


def _missing_required_files(root_dir: Path, required_files: tuple[str, ...] | list[str]) -> list[str]:
    missing = []
    for relative_path in required_files:
        if not (root_dir / relative_path).exists():
            missing.append(relative_path)
    return missing


def _env_prefix_for_spec(spec_env_prefix: str | None) -> Path | None:
    if spec_env_prefix is None:
        return None
    return project_root() / spec_env_prefix


def _python_version_for_env(env_prefix: Path | None) -> str:
    if env_prefix and env_prefix.exists():
        conda_bin = project_root() / ".tools" / "miniforge3" / "bin" / "conda"
        if conda_bin.exists():
            try:
                result = subprocess.run(
                    [
                        str(conda_bin),
                        "run",
                        "--prefix",
                        str(env_prefix),
                        "python",
                        "-c",
                        "import sys; print('.'.join(map(str, sys.version_info[:3])))",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                version = result.stdout.strip()
                if version:
                    return version
            except (subprocess.CalledProcessError, FileNotFoundError):
                pass
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _python_matches_requirement(required: str, actual: str) -> bool:
    actual_parts = actual.split(".")
    if len(actual_parts) < 2:
        return required in actual

    try:
        actual_major = int(actual_parts[0])
        actual_minor = int(actual_parts[1])
    except ValueError:
        return required in actual

    if "-" in required:
        lower, upper = required.split("-", 1)

        def parse_bound(bound: str) -> tuple[int, int]:
            major_text, minor_text = bound.split(".", 1)
            return int(major_text), int(minor_text)

        try:
            lower_major, lower_minor = parse_bound(lower)
            upper_major, upper_minor = parse_bound(upper)
        except ValueError:
            return required in actual

        actual_pair = (actual_major, actual_minor)
        return (lower_major, lower_minor) <= actual_pair <= (upper_major, upper_minor)

    return actual == required or actual.startswith(f"{required}.")


def _preferred_device_for_env(env_prefix: Path | None) -> str:
    requested_device = os.environ.get("HEADMESH_DEVICE", "auto").strip()
    if requested_device == "cpu":
        return "cpu"
    if requested_device not in {"auto"} and not requested_device.startswith("cuda"):
        return requested_device or "cpu"
    if env_prefix is None or not env_prefix.exists():
        return "cpu"

    conda_bin = project_root() / ".tools" / "miniforge3" / "bin" / "conda"
    if not conda_bin.exists():
        return "cpu"

    probe_device = "cuda" if requested_device == "auto" else requested_device
    runtime_home = project_root() / ".runtime" / "home"
    runtime_home.parent.mkdir(parents=True, exist_ok=True)
    probe_code = (
        "import torch\n"
        f"device = {probe_device!r}\n"
        "if not torch.cuda.is_available():\n"
        "    raise SystemExit(1)\n"
        "a = torch.randn(32, 32, device=device)\n"
        "b = torch.randn(32, 32, device=device)\n"
        "_ = (a @ b).mean().item()\n"
    )
    try:
        subprocess.run(
            [
                str(conda_bin),
                "run",
                "--prefix",
                str(env_prefix),
                "python",
                "-c",
                probe_code,
            ],
            check=True,
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "HOME": str(runtime_home),
            },
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "cpu"
    return probe_device


def _baseline_command(baseline_name: str, subject_dir: Path, output_dir: Path, repo_root: Path) -> str:
    images_dir = _images_dir_for_subject(subject_dir)
    runtime_home = project_root() / ".runtime" / "home"
    runtime_home.parent.mkdir(parents=True, exist_ok=True)
    spec = get_baseline_spec(baseline_name)
    env_prefix = _env_prefix_for_spec(spec.env_prefix)
    device = _preferred_device_for_env(env_prefix)
    python_command = "python"
    if env_prefix and env_prefix.exists():
        conda_bin = project_root() / ".tools" / "miniforge3" / "bin" / "conda"
        python_command = (
            f"HOME={shlex.quote(str(runtime_home))} "
            f"{shlex.quote(str(conda_bin))} run --prefix {shlex.quote(str(env_prefix))} python"
        )
    if baseline_name == "mica":
        return (
            f"cd {shlex.quote(str(project_root()))} && "
            f"{python_command} -m src.baselines.mica_custom "
            f"--mica-root {shlex.quote(str(repo_root))} "
            f"--input-dir {shlex.quote(str(images_dir))} "
            f"--output-dir {shlex.quote(str(output_dir / 'mica_output'))} "
            f"--arcface-dir {shlex.quote(str(output_dir / 'arcface'))} "
            f"--model-path {shlex.quote(str(repo_root / 'data/pretrained/mica.tar'))} "
            f"--device {shlex.quote(device)}"
        )
    if baseline_name == "deca":
        return (
            f"cd {shlex.quote(str(project_root()))} && "
            f"{python_command} -m src.baselines.deca_custom "
            f"--deca-root {shlex.quote(str(repo_root))} "
            f"--input-dir {shlex.quote(str(images_dir))} "
            f"--output-dir {shlex.quote(str(output_dir / 'deca_output'))} "
            f"--model-path {shlex.quote(str(repo_root / 'data/deca_model.tar'))} "
            f"--device {shlex.quote(device)}"
        )
    raise ValueError(f"Unsupported baseline: {baseline_name}")


def run_baseline_entrypoint(baseline_name: str, subject_dir: Path, output_dir: Path) -> None:
    spec = get_baseline_spec(baseline_name)
    ensure_dir(output_dir)
    missing_files = _missing_required_files(spec.root_dir, list(spec.required_files))
    env_prefix = _env_prefix_for_spec(spec.env_prefix)
    environment_ready = env_prefix.exists() if env_prefix else True
    python_version = _python_version_for_env(env_prefix)
    command = _baseline_command(
        baseline_name=baseline_name,
        subject_dir=subject_dir,
        output_dir=output_dir,
        repo_root=spec.root_dir,
    )

    status_name = "ready_for_integration"
    message = "Baseline repository exists. Next step: prepare the matching runtime environment and weights."
    if not spec.root_dir.exists():
        status_name = "missing_repository"
        message = "Baseline repository is missing. Clone it into third_party first."
    elif not environment_ready:
        status_name = "blocked_missing_environment"
        message = "Baseline repository exists, but the dedicated runtime environment has not been created yet."
    elif missing_files:
        status_name = "blocked_missing_assets"
        message = (
            "Baseline repository exists, but required weights or FLAME assets are missing. "
            "See missing_required_files and generated command."
        )
    elif not _python_matches_requirement(spec.recommended_python, python_version):
        status_name = "blocked_python_version"
        message = (
            "Baseline assets are present, but the current interpreter version does not match the repository's expected range."
        )

    status = {
        "baseline": baseline_name,
        "subject_dir": str(subject_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "baseline_root": str(spec.root_dir.resolve()),
        "expected_entrypoint": spec.expected_entrypoint,
        "recommended_python": spec.recommended_python,
        "current_python": python_version,
        "env_prefix": str(env_prefix.resolve()) if env_prefix else None,
        "environment_ready": environment_ready,
        "required_files": list(spec.required_files),
        "missing_required_files": missing_files,
        "generated_command": command,
        "status": status_name,
        "message": message,
    }

    write_json(output_dir / "baseline_status.json", status)
    command_script = output_dir / "run_command.sh"
    command_script.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\n{command}\n", encoding="utf-8")
