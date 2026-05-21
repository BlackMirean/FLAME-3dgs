from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from src.utils.io import ensure_dir, read_json, write_json


MICA_MM_SCALE = 1.0
DECA_TO_MM_SCALE = 1000.0


@dataclass
class ObservationFusionRecord:
    image_id: str
    image_path: str
    view_hint: str
    mica_available: bool
    mica_method: str | None
    mica_confidence: float | None
    deca_available: bool
    deca_exp_norm: float | None
    deca_pose_norm: float | None
    deca_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "view_hint": self.view_hint,
            "mica_available": self.mica_available,
            "mica_method": self.mica_method,
            "mica_confidence": self.mica_confidence,
            "deca_available": self.deca_available,
            "deca_exp_norm": self.deca_exp_norm,
            "deca_pose_norm": self.deca_pose_norm,
            "deca_weight": self.deca_weight,
        }


def _load_subject_manifest(subject_dir: Path) -> list[dict[str, Any]]:
    manifest_path = subject_dir / "manifest.json"
    if manifest_path.exists():
        payload = read_json(manifest_path)
        return list(payload.get("observations", []))

    images_dir = subject_dir / "images"
    if images_dir.exists():
        observations = []
        for image_path in sorted(images_dir.iterdir()):
            if image_path.is_file():
                observations.append(
                    {
                        "image_path": str(image_path.resolve()),
                        "original_path": str(image_path.resolve()),
                        "view_hint": "unknown",
                    }
                )
        return observations
    raise FileNotFoundError(f"Could not find manifest or images under {subject_dir}")


def _image_id_from_path(path_value: str) -> str:
    return Path(path_value).stem


def _load_mesh_vertices(mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(mesh_path, process=False)
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int64)


def _load_mica_vertices(mica_dir: Path, image_id: str) -> np.ndarray | None:
    mesh_path = mica_dir / image_id / "mesh.obj"
    if not mesh_path.exists():
        return None
    vertices, _faces = _load_mesh_vertices(mesh_path)
    return vertices * MICA_MM_SCALE


def _load_deca_vertices(deca_dir: Path, image_id: str) -> np.ndarray | None:
    canonical_vertices = deca_dir / image_id / "canonical_vertices.npy"
    if canonical_vertices.exists():
        return np.load(canonical_vertices).astype(np.float32) * DECA_TO_MM_SCALE

    mesh_path = deca_dir / image_id / "canonical_mesh.obj"
    if mesh_path.exists():
        vertices, _faces = _load_mesh_vertices(mesh_path)
        return vertices * DECA_TO_MM_SCALE

    fallback_mesh = deca_dir / image_id / "mesh.obj"
    if fallback_mesh.exists():
        vertices, _faces = _load_mesh_vertices(fallback_mesh)
        return vertices * DECA_TO_MM_SCALE
    return None


def _load_mica_alignment_payload(mica_dir: Path, image_id: str) -> dict[str, Any] | None:
    alignment_path = mica_dir / image_id / "alignment.json"
    if not alignment_path.exists():
        return None
    payload = read_json(alignment_path)
    return payload if isinstance(payload, dict) else None


def _mica_method_confidence(method: str | None) -> float:
    if method == "fan":
        return 1.0
    if method == "haar_frontal":
        return 0.82
    if method == "haar_profile":
        return 0.72
    if method == "haar_profile_flipped":
        return 0.68
    if method and method.startswith("heuristic"):
        return 0.46
    return 0.60


def _mica_confidence_from_payload(payload: dict[str, Any] | None) -> tuple[str | None, float]:
    if payload is None:
        return None, 1.0

    method_value = payload.get("method")
    method = str(method_value) if method_value is not None else None
    confidence = _mica_method_confidence(method)

    detector_value = payload.get("detector_score")
    if isinstance(detector_value, (int, float)):
        detector_score = float(detector_value)
        if method == "fan":
            confidence += float(np.clip((detector_score - 10.0) * 0.02, -0.03, 0.03))
        elif method == "haar_frontal":
            confidence += float(np.clip((detector_score - 5.0) * 0.03, -0.04, 0.04))
        elif method == "haar_profile":
            confidence += float(np.clip((detector_score - 4.5) * 0.03, -0.04, 0.04))
        elif method == "haar_profile_flipped":
            confidence += float(np.clip((detector_score - 4.4) * 0.03, -0.04, 0.04))
        elif method and method.startswith("heuristic"):
            confidence += float(np.clip((detector_score - 2.0) * 0.03, -0.03, 0.02))

    return method, float(np.clip(confidence, 0.25, 1.0))


def _load_faces(mica_dir: Path, deca_dir: Path) -> np.ndarray:
    for mesh_path in (
        mica_dir / "003" / "mesh.obj",
        mica_dir / "004" / "mesh.obj",
        deca_dir / "001" / "canonical_mesh.obj",
        deca_dir / "001" / "mesh.obj",
    ):
        if mesh_path.exists():
            _vertices, faces = _load_mesh_vertices(mesh_path)
            return faces
    raise FileNotFoundError("Could not find any mesh faces in MICA or DECA outputs")


def _deca_quality_weight(exp_norm: float | None, pose_norm: float | None) -> float:
    if exp_norm is None or pose_norm is None:
        return 1.0
    return 1.0 / (1.0 + 0.35 * exp_norm + 0.15 * pose_norm)


def _normalize_weights(weights: list[float]) -> np.ndarray:
    if not weights:
        return np.empty((0,), dtype=np.float32)
    array = np.asarray(weights, dtype=np.float32)
    total = float(array.sum())
    if total <= 0:
        return np.ones_like(array) / len(array)
    return array / total


def _weighted_average(stack: list[np.ndarray], weights: list[float]) -> np.ndarray:
    if not stack:
        raise ValueError("Cannot average an empty stack")
    if len(stack) == 1:
        return stack[0]
    normalized = _normalize_weights(weights)
    stacked = np.stack(stack, axis=0)
    return np.tensordot(normalized, stacked, axes=(0, 0)).astype(np.float32)


def _mica_weight(num_deca_views: int) -> float:
    if num_deca_views <= 1:
        return 0.85
    if num_deca_views <= 3:
        return 0.75
    return 0.65


def _primary_view(records: list[ObservationFusionRecord]) -> str | None:
    scored: list[tuple[float, str]] = []
    for record in records:
        if not record.deca_available:
            continue
        exp_norm = record.deca_exp_norm if record.deca_exp_norm is not None else 0.0
        pose_norm = record.deca_pose_norm if record.deca_pose_norm is not None else 0.0
        penalty = exp_norm + 0.5 * pose_norm
        if record.mica_available:
            penalty -= 0.25
        scored.append((penalty, record.image_id))
    if not scored:
        for record in records:
            if record.mica_available:
                return record.image_id
        return None
    scored.sort()
    return scored[0][1]


def _save_mesh(output_dir: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(output_dir / "fused_mesh.obj")
    mesh.export(output_dir / "fused_mesh.ply")
    np.save(output_dir / "fused_vertices.npy", vertices)


def run_fusion(
    subject_dir: Path,
    mica_dir: Path,
    deca_dir: Path,
    output_dir: Path,
) -> None:
    observations = _load_subject_manifest(subject_dir)
    faces = _load_faces(mica_dir, deca_dir)

    records: list[ObservationFusionRecord] = []
    mica_vertices_stack: list[np.ndarray] = []
    mica_weights: list[float] = []
    deca_vertices_stack: list[np.ndarray] = []
    deca_weights: list[float] = []

    for observation in observations:
        image_id = _image_id_from_path(str(observation["image_path"]))
        mica_vertices = _load_mica_vertices(mica_dir, image_id)
        mica_method = None
        mica_confidence = None
        if mica_vertices is not None:
            mica_method, mica_confidence = _mica_confidence_from_payload(
                _load_mica_alignment_payload(mica_dir, image_id)
            )
        deca_vertices = _load_deca_vertices(deca_dir, image_id)

        exp_norm = None
        pose_norm = None
        exp_path = deca_dir / image_id / "exp.npy"
        pose_path = deca_dir / image_id / "pose.npy"
        if exp_path.exists():
            exp_norm = float(np.linalg.norm(np.load(exp_path)))
        if pose_path.exists():
            pose_norm = float(np.linalg.norm(np.load(pose_path)))

        quality = _deca_quality_weight(exp_norm, pose_norm) if deca_vertices is not None else 0.0
        records.append(
            ObservationFusionRecord(
                image_id=image_id,
                image_path=str(observation["image_path"]),
                view_hint=str(observation.get("view_hint", "unknown")),
                mica_available=mica_vertices is not None,
                mica_method=mica_method,
                mica_confidence=mica_confidence,
                deca_available=deca_vertices is not None,
                deca_exp_norm=exp_norm,
                deca_pose_norm=pose_norm,
                deca_weight=quality,
            )
        )

        if mica_vertices is not None:
            mica_vertices_stack.append(mica_vertices.astype(np.float32))
            mica_weights.append(float(mica_confidence if mica_confidence is not None else 1.0))
        if deca_vertices is not None:
            deca_vertices_stack.append(deca_vertices.astype(np.float32))
            deca_weights.append(quality)

    if not mica_vertices_stack and not deca_vertices_stack:
        raise RuntimeError("No usable MICA or DECA observations were found for fusion")

    mica_reference = None
    if mica_vertices_stack:
        mica_reference = _weighted_average(mica_vertices_stack, mica_weights)

    deca_reference = None
    if deca_vertices_stack:
        deca_reference = _weighted_average(deca_vertices_stack, deca_weights)

    if mica_reference is not None and deca_reference is not None:
        deca_reference = deca_reference + (mica_reference.mean(axis=0) - deca_reference.mean(axis=0))
        fused_vertices = (
            _mica_weight(len(deca_vertices_stack)) * mica_reference
            + (1.0 - _mica_weight(len(deca_vertices_stack))) * deca_reference
        ).astype(np.float32)
    elif mica_reference is not None:
        fused_vertices = mica_reference
    else:
        fused_vertices = deca_reference

    ensure_dir(output_dir)
    _save_mesh(output_dir, fused_vertices, faces)

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "mica_dir": str(mica_dir.resolve()),
        "deca_dir": str(deca_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "mode": "single_view" if len(observations) == 1 else "multi_view",
        "num_observations": len(observations),
        "num_mica_observations": len(mica_vertices_stack),
        "num_deca_observations": len(deca_vertices_stack),
        "mica_confidence_mean": None if not mica_weights else float(np.mean(mica_weights)),
        "mica_confidence_min": None if not mica_weights else float(np.min(mica_weights)),
        "fusion_strategy": {
            "single_view": "MICA preferred, DECA fallback, or weighted MICA+DECA if both exist",
            "multi_view": "Confidence-weighted MICA identity anchor blended with weighted DECA canonical average",
        },
        "weights": {
            "mica_weight": None if mica_reference is None or deca_reference is None else _mica_weight(len(deca_vertices_stack)),
            "deca_weight": None if mica_reference is None or deca_reference is None else 1.0 - _mica_weight(len(deca_vertices_stack)),
        },
        "primary_view": _primary_view(records),
        "observations": [record.to_dict() for record in records],
    }
    write_json(output_dir / "fusion_summary.json", summary)
