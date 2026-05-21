from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from src.fitting.fusion import (
    _deca_quality_weight,
    _image_id_from_path,
    _load_deca_vertices,
    _load_faces,
    _load_mica_alignment_payload,
    _load_mica_vertices,
    _load_subject_manifest,
    _mica_confidence_from_payload,
)
from src.utils.io import ensure_dir, write_json


@dataclass
class EnhancementSource:
    image_id: str
    source: str
    weight: float
    mica_method: str | None
    mica_confidence: float | None
    deca_weight: float | None
    residual_mean_abs_mm: float
    residual_max_abs_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "source": self.source,
            "weight": self.weight,
            "mica_method": self.mica_method,
            "mica_confidence": self.mica_confidence,
            "deca_weight": self.deca_weight,
            "residual_mean_abs_mm": self.residual_mean_abs_mm,
            "residual_max_abs_mm": self.residual_max_abs_mm,
        }


def _load_refined_mesh(refined_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mesh_path = refined_dir / "refined_mesh.obj"
    mesh = trimesh.load(mesh_path, process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    return vertices, faces, normals


def _build_adjacency(num_vertices: int, faces: np.ndarray) -> list[np.ndarray]:
    neighbors = [set() for _ in range(num_vertices)]
    for i0, i1, i2 in faces:
        a = int(i0)
        b = int(i1)
        c = int(i2)
        neighbors[a].update([b, c])
        neighbors[b].update([a, c])
        neighbors[c].update([a, b])
    return [np.asarray(sorted(item), dtype=np.int64) for item in neighbors]


def _smooth_scalar_field(
    values: np.ndarray,
    adjacency: list[np.ndarray],
    iterations: int,
    alpha: float,
) -> np.ndarray:
    current = values.astype(np.float32).copy()
    for _ in range(max(iterations, 0)):
        updated = current.copy()
        for index, neighbor_ids in enumerate(adjacency):
            if neighbor_ids.size == 0:
                continue
            neighbor_mean = float(current[neighbor_ids].mean())
            updated[index] = (1.0 - alpha) * current[index] + alpha * neighbor_mean
        current = updated
    return current


def _aggregate_weighted_average(stack: list[np.ndarray], weights: list[float]) -> np.ndarray:
    if not stack:
        raise ValueError("Cannot aggregate an empty residual stack")
    if len(stack) == 1:
        return stack[0].astype(np.float32)
    weight_array = np.asarray(weights, dtype=np.float32)
    weight_array = np.clip(weight_array, a_min=1e-6, a_max=None)
    weight_array = weight_array / weight_array.sum()
    stacked = np.stack(stack, axis=0)
    return np.tensordot(weight_array, stacked, axes=(0, 0)).astype(np.float32)


def _source_weight_mica(confidence: float) -> float:
    return float(np.clip(0.85 * confidence, 0.18, 1.0))


def _source_weight_deca(deca_weight: float) -> float:
    return float(np.clip(0.55 * deca_weight, 0.12, 0.60))


def run_enhancement(
    subject_dir: Path,
    mica_dir: Path,
    deca_dir: Path,
    refined_dir: Path,
    output_dir: Path,
    clip_mm: float | None = None,
    smoothing_iterations: int | None = None,
    smoothing_alpha: float = 0.38,
    enhancement_strength: float = 0.82,
) -> None:
    observations = _load_subject_manifest(subject_dir)
    refined_vertices, faces, normals = _load_refined_mesh(refined_dir)
    if faces.shape[0] == 0:
        faces = _load_faces(mica_dir, deca_dir)

    is_single_view = len(observations) == 1
    signed_clip_mm = clip_mm if clip_mm is not None else (1.25 if is_single_view else 1.75)
    smooth_iters = smoothing_iterations if smoothing_iterations is not None else (8 if is_single_view else 6)

    residual_stack: list[np.ndarray] = []
    residual_weights: list[float] = []
    sources: list[EnhancementSource] = []

    for observation in observations:
        image_id = _image_id_from_path(str(observation["image_path"]))

        mica_vertices = _load_mica_vertices(mica_dir, image_id)
        if mica_vertices is not None:
            mica_method, mica_confidence = _mica_confidence_from_payload(
                _load_mica_alignment_payload(mica_dir, image_id)
            )
            mica_confidence = float(mica_confidence)
            residual_vector = mica_vertices.astype(np.float32) - refined_vertices
            signed = np.sum(residual_vector * normals, axis=1).astype(np.float32)
            signed = np.clip(signed, -signed_clip_mm, signed_clip_mm)
            residual_stack.append(signed)
            residual_weights.append(_source_weight_mica(mica_confidence))
            sources.append(
                EnhancementSource(
                    image_id=image_id,
                    source="mica",
                    weight=_source_weight_mica(mica_confidence),
                    mica_method=mica_method,
                    mica_confidence=mica_confidence,
                    deca_weight=None,
                    residual_mean_abs_mm=float(np.abs(signed).mean()),
                    residual_max_abs_mm=float(np.abs(signed).max()),
                )
            )

        deca_vertices = _load_deca_vertices(deca_dir, image_id)
        if deca_vertices is not None:
            exp_path = deca_dir / image_id / "exp.npy"
            pose_path = deca_dir / image_id / "pose.npy"
            exp_norm = float(np.linalg.norm(np.load(exp_path))) if exp_path.exists() else None
            pose_norm = float(np.linalg.norm(np.load(pose_path))) if pose_path.exists() else None
            deca_weight = _deca_quality_weight(exp_norm, pose_norm)
            residual_vector = deca_vertices.astype(np.float32) - refined_vertices
            signed = np.sum(residual_vector * normals, axis=1).astype(np.float32)
            signed = np.clip(signed, -signed_clip_mm, signed_clip_mm)
            residual_stack.append(signed)
            residual_weights.append(_source_weight_deca(deca_weight))
            sources.append(
                EnhancementSource(
                    image_id=image_id,
                    source="deca",
                    weight=_source_weight_deca(deca_weight),
                    mica_method=None,
                    mica_confidence=None,
                    deca_weight=float(deca_weight),
                    residual_mean_abs_mm=float(np.abs(signed).mean()),
                    residual_max_abs_mm=float(np.abs(signed).max()),
                )
            )

    if not residual_stack:
        raise RuntimeError("Enhancement requires at least one MICA or DECA observation")

    raw_displacement_mm = _aggregate_weighted_average(residual_stack, residual_weights)
    adjacency = _build_adjacency(refined_vertices.shape[0], faces)
    smoothed_displacement_mm = _smooth_scalar_field(
        raw_displacement_mm,
        adjacency=adjacency,
        iterations=smooth_iters,
        alpha=smoothing_alpha,
    )
    smoothed_displacement_mm = np.clip(smoothed_displacement_mm, -signed_clip_mm, signed_clip_mm)

    support_confidence = float(np.clip(np.mean(residual_weights), 0.0, 1.0))
    final_displacement_mm = (
        smoothed_displacement_mm * enhancement_strength * (0.82 + 0.18 * support_confidence)
    ).astype(np.float32)
    enhanced_vertices = (refined_vertices + normals * final_displacement_mm[:, None]).astype(np.float32)

    ensure_dir(output_dir)
    enhanced_mesh = trimesh.Trimesh(vertices=enhanced_vertices, faces=faces, process=False)
    enhanced_mesh.export(output_dir / "enhanced_mesh.obj")
    enhanced_mesh.export(output_dir / "enhanced_mesh.ply")
    np.save(output_dir / "enhanced_vertices.npy", enhanced_vertices)
    np.save(output_dir / "detail_displacement_mm.npy", final_displacement_mm)
    np.save(output_dir / "raw_detail_displacement_mm.npy", raw_displacement_mm.astype(np.float32))
    np.save(output_dir / "smoothed_detail_displacement_mm.npy", smoothed_displacement_mm.astype(np.float32))

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "mica_dir": str(mica_dir.resolve()),
        "deca_dir": str(deca_dir.resolve()),
        "refined_dir": str(refined_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "mode": "single_view" if is_single_view else "multi_view",
        "num_observations": len(observations),
        "num_sources": len(sources),
        "num_mica_sources": int(sum(1 for item in sources if item.source == "mica")),
        "num_deca_sources": int(sum(1 for item in sources if item.source == "deca")),
        "parameters": {
            "clip_mm": signed_clip_mm,
            "smoothing_iterations": smooth_iters,
            "smoothing_alpha": smoothing_alpha,
            "enhancement_strength": enhancement_strength,
        },
        "support_confidence_mean": support_confidence,
        "displacement_stats_mm": {
            "raw_mean_abs": float(np.abs(raw_displacement_mm).mean()),
            "raw_max_abs": float(np.abs(raw_displacement_mm).max()),
            "smoothed_mean_abs": float(np.abs(smoothed_displacement_mm).mean()),
            "smoothed_max_abs": float(np.abs(smoothed_displacement_mm).max()),
            "final_mean_abs": float(np.abs(final_displacement_mm).mean()),
            "final_max_abs": float(np.abs(final_displacement_mm).max()),
        },
        "note": "This is a geometry residual enhancement layer built from canonical mesh residuals. It is not a true photometric detail or wrinkle reconstruction stage.",
        "sources": [item.to_dict() for item in sources],
    }
    write_json(output_dir / "enhancement_summary.json", summary)
