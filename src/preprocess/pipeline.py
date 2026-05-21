from __future__ import annotations

import shutil
from pathlib import Path

from src.preprocess.models import Observation, SubjectManifest
from src.utils.io import ensure_dir, read_json, sha1_for_file, write_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

VIEW_KEYWORDS = {
    "front": "frontal",
    "frontal": "frontal",
    "left": "left",
    "right": "right",
    "profile": "profile",
    "side": "profile",
    "half": "half_profile",
    "quarter": "half_profile",
}


def load_preprocess_config(config_path: Path | None) -> dict[str, object]:
    default_config = {
        "copy_mode": "copy",
        "allowed_extensions": sorted(IMAGE_EXTENSIONS),
        "single_subject_name": "subject_0001",
    }
    if config_path is None:
        return default_config

    user_config = read_json(config_path)
    default_config.update(user_config)
    return default_config


def infer_view_hint(image_path: Path) -> str:
    stem = image_path.stem.lower()
    for keyword, label in VIEW_KEYWORDS.items():
        if keyword in stem:
            return label
    return "unknown"


def discover_subject_inputs(input_dir: Path, single_subject_name: str) -> dict[str, list[Path]]:
    direct_images = sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if direct_images:
        return {single_subject_name: direct_images}

    subjects: dict[str, list[Path]] = {}
    for subject_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        images = sorted(
            path for path in subject_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            subjects[subject_dir.name] = images
    return subjects


def materialize_image(source_path: Path, target_path: Path, copy_mode: str) -> None:
    ensure_dir(target_path.parent)
    if copy_mode == "copy":
        shutil.copy2(source_path, target_path)
        return
    if copy_mode == "symlink":
        if target_path.exists() or target_path.is_symlink():
            target_path.unlink()
        target_path.symlink_to(source_path.resolve())
        return
    if copy_mode == "none":
        return
    raise ValueError(f"Unsupported copy mode: {copy_mode}")


def build_subject_manifest(subject_id: str, images: list[Path], output_dir: Path, copy_mode: str) -> SubjectManifest:
    subject_dir = ensure_dir(output_dir / subject_id)
    images_dir = ensure_dir(subject_dir / "images")

    manifest = SubjectManifest(subject_id=subject_id, source_type="images")
    for index, image_path in enumerate(images, start=1):
        target_name = f"{index:03d}{image_path.suffix.lower()}"
        target_path = images_dir / target_name
        materialize_image(image_path, target_path, copy_mode)

        stored_path = image_path if copy_mode == "none" else target_path
        observation = Observation(
            image_path=str(stored_path.resolve()),
            original_path=str(image_path.resolve()),
            file_sha1=sha1_for_file(image_path),
            file_size_bytes=image_path.stat().st_size,
            view_hint=infer_view_hint(image_path),
        )
        manifest.observations.append(observation)
    return manifest


def run_preprocess(input_dir: Path, output_dir: Path, config_path: Path | None = None) -> None:
    config = load_preprocess_config(config_path)
    subjects = discover_subject_inputs(
        input_dir=input_dir,
        single_subject_name=str(config["single_subject_name"]),
    )
    if not subjects:
        raise FileNotFoundError(f"No supported images found under {input_dir}")

    summary: dict[str, object] = {
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "subjects": [],
    }

    for subject_id, images in subjects.items():
        manifest = build_subject_manifest(
            subject_id=subject_id,
            images=images,
            output_dir=output_dir,
            copy_mode=str(config["copy_mode"]),
        )
        write_json(output_dir / subject_id / "manifest.json", manifest.to_dict())
        summary["subjects"].append(
            {
                "subject_id": subject_id,
                "num_observations": len(manifest.observations),
            }
        )

    write_json(output_dir / "summary.json", summary)

