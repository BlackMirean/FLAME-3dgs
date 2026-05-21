from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from src.fitting.fusion import (
    DECA_TO_MM_SCALE,
    _deca_quality_weight,
    _image_id_from_path,
    _load_mica_alignment_payload,
    _load_deca_vertices,
    _load_faces,
    _load_mesh_vertices,
    _load_mica_vertices,
    _mica_confidence_from_payload,
    _load_subject_manifest,
    _weighted_average,
)
from src.preprocess.enrich import enrich_subject_manifest
from src.utils.io import ensure_dir, write_json

FACE_OUTLINE_INDICES = list(range(17)) + list(range(26, 16, -1))


@dataclass
class RefinementObservation:
    image_id: str
    image_path: str
    view_hint: str
    view_weight: float
    quality_score: float
    mica_available: bool
    mica_method: str | None
    mica_confidence: float | None
    exp_norm: float
    pose_norm: float
    image_width: int
    image_height: int
    bbox: dict[str, Any] | None
    face_mask_path: str | None
    face_contour_path: str | None
    shape_init: np.ndarray
    exp_init: np.ndarray
    pose_init: np.ndarray
    cam_init: np.ndarray
    target_landmarks2d: np.ndarray
    target_contour2d: np.ndarray
    contour_available: bool
    contour_weight: float
    uv_vertex_indices: np.ndarray
    uv_points2d: np.ndarray
    uv_confidences: np.ndarray
    uv_target_normals: np.ndarray
    uv_normal_confidences: np.ndarray
    uv_match_count: int
    target_canonical_mm: np.ndarray
    target_mesh_mm: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": self.image_path,
            "view_hint": self.view_hint,
            "view_weight": self.view_weight,
            "quality_score": self.quality_score,
            "mica_available": self.mica_available,
            "mica_method": self.mica_method,
            "mica_confidence": self.mica_confidence,
            "exp_norm": self.exp_norm,
            "pose_norm": self.pose_norm,
            "contour_available": self.contour_available,
            "contour_weight": self.contour_weight,
            "uv_match_count": self.uv_match_count,
            "uv_confidence_mean": None if self.uv_confidences.size == 0 else float(np.mean(self.uv_confidences)),
            "uv_normals_available": bool(self.uv_target_normals.size > 0),
            "uv_normal_confidence_mean": (
                None if self.uv_normal_confidences.size == 0 else float(np.mean(self.uv_normal_confidences))
            ),
            "uv_normal_confidence_nonzero_mean": (
                None
                if not np.any(self.uv_normal_confidences > 0.0)
                else float(np.mean(self.uv_normal_confidences[self.uv_normal_confidences > 0.0]))
            ),
            "face_mask_path": self.face_mask_path,
            "face_contour_path": self.face_contour_path,
        }


@dataclass
class RefinementConfig:
    warmup_steps: int = 60
    joint_steps: int = 140
    warmup_lr: float = 2.5e-2
    joint_lr: float = 1.0e-2


def _add_deca_repo_to_path(deca_root: Path) -> None:
    root = str(deca_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _save_mesh(path: Path, vertices_mm: np.ndarray, faces: np.ndarray) -> None:
    mesh = trimesh.Trimesh(vertices=vertices_mm, faces=faces, process=False)
    mesh.export(path)


def _batch_orth_proj(points: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    camera = camera.view(-1, 1, 3)
    points_xy = points[:, :, :2] + camera[:, :, 1:]
    points_with_depth = torch.cat([points_xy, points[:, :, 2:]], dim=2)
    return camera[:, :, 0:1] * points_with_depth


def _load_mm_vertices(mesh_path: Path) -> np.ndarray:
    vertices, _faces = _load_mesh_vertices(mesh_path)
    return vertices.astype(np.float32) * DECA_TO_MM_SCALE


def _normalize_view_weights(weights: list[float]) -> np.ndarray:
    if not weights:
        return np.empty((0,), dtype=np.float32)
    array = np.asarray(weights, dtype=np.float32)
    array = np.clip(array, a_min=1e-6, a_max=None)
    return array / array.sum()


def _load_target_contour(path_value: str | None, sample_count: int = 96) -> tuple[np.ndarray, bool]:
    if not path_value:
        return np.zeros((sample_count, 2), dtype=np.float32), False
    contour_path = Path(path_value)
    if not contour_path.exists():
        return np.zeros((sample_count, 2), dtype=np.float32), False
    contour = np.load(contour_path).astype(np.float32)
    if contour.ndim != 2 or contour.shape[1] != 2 or contour.shape[0] == 0:
        return np.zeros((sample_count, 2), dtype=np.float32), False
    if contour.shape[0] == sample_count:
        return contour, True
    if contour.shape[0] > sample_count:
        indices = np.linspace(0, contour.shape[0] - 1, sample_count).round().astype(np.int32)
        return contour[indices], True
    padding = np.repeat(contour[-1:], sample_count - contour.shape[0], axis=0)
    return np.concatenate([contour, padding], axis=0).astype(np.float32), True


def _estimate_similarity_transform(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray | None:
    if source_points.shape != target_points.shape or source_points.ndim != 2 or source_points.shape[1] != 2:
        return None
    matrix, _inliers = cv2.estimateAffinePartial2D(
        source_points.astype(np.float32),
        target_points.astype(np.float32),
        method=cv2.LMEDS,
    )
    if matrix is None:
        return None
    return matrix.astype(np.float32)


def _apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points.astype(np.float32), np.ones((points.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    return (homogeneous @ matrix.T).astype(np.float32)


def _quality_weight(quality_score: float | None) -> float:
    if quality_score is None:
        return 1.0
    return 0.55 + 0.45 * float(np.clip(quality_score, 0.0, 1.0))


def _contour_reliability_weight(
    quality_score: float,
    exp_norm: float,
    pose_norm: float,
    mica_confidence: float | None,
) -> float:
    quality_term = 0.35 + 0.65 * float(np.clip(quality_score, 0.0, 1.0))
    exp_term = 1.0 / (1.0 + 0.45 * max(float(exp_norm), 0.0))
    pose_term = 1.0 / (1.0 + 0.25 * max(float(pose_norm), 0.0))
    mica_term = 0.90 + 0.10 * float(np.clip(1.0 if mica_confidence is None else mica_confidence, 0.0, 1.0))
    return float(np.clip(quality_term * exp_term * pose_term * mica_term, 0.0, 1.0))


def _weighted_indexed_smooth_l1(
    prediction: torch.Tensor,
    indices: torch.Tensor,
    target: torch.Tensor,
    point_weights: torch.Tensor,
    view_weights: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape[0] == 0 or indices.shape[1] == 0:
        return torch.zeros((), dtype=view_weights.dtype, device=view_weights.device)

    clamped_indices = torch.clamp(indices, min=0, max=prediction.shape[1] - 1)
    batch_indices = torch.arange(prediction.shape[0], device=prediction.device)[:, None]
    gathered = prediction[batch_indices, clamped_indices]

    point_loss = F.smooth_l1_loss(gathered, target, reduction="none").mean(dim=2)
    point_loss = point_loss * point_weights
    per_view = torch.sum(point_loss, dim=1) / torch.clamp(torch.sum(point_weights, dim=1), min=1e-6)
    has_points = (torch.sum(point_weights, dim=1) > 0).to(view_weights.dtype)
    normalizer = torch.clamp(torch.sum(view_weights * has_points), min=1e-6)
    return torch.sum(view_weights * per_view * has_points) / normalizer


def _weighted_indexed_cosine_distance(
    prediction: torch.Tensor,
    indices: torch.Tensor,
    target: torch.Tensor,
    point_weights: torch.Tensor,
    view_weights: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape[0] == 0 or indices.shape[1] == 0:
        return torch.zeros((), dtype=view_weights.dtype, device=view_weights.device)

    clamped_indices = torch.clamp(indices, min=0, max=prediction.shape[1] - 1)
    batch_indices = torch.arange(prediction.shape[0], device=prediction.device)[:, None]
    gathered = prediction[batch_indices, clamped_indices]
    gathered = F.normalize(gathered, dim=2, eps=1e-6)
    target = F.normalize(target, dim=2, eps=1e-6)
    point_loss = (1.0 - torch.sum(gathered * target, dim=2)) * point_weights
    per_view = torch.sum(point_loss, dim=1) / torch.clamp(torch.sum(point_weights, dim=1), min=1e-6)
    has_points = (torch.sum(point_weights, dim=1) > 0).to(view_weights.dtype)
    normalizer = torch.clamp(torch.sum(view_weights * has_points), min=1e-6)
    return torch.sum(view_weights * per_view * has_points) / normalizer


def _vertex_normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    if vertices.shape[0] == 0:
        return vertices
    face_vertices0 = vertices[:, faces[:, 0], :]
    face_vertices1 = vertices[:, faces[:, 1], :]
    face_vertices2 = vertices[:, faces[:, 2], :]
    face_normals = torch.cross(face_vertices1 - face_vertices0, face_vertices2 - face_vertices0, dim=2)
    vertex_normals = torch.zeros_like(vertices)
    for corner in range(3):
        indices = faces[:, corner].view(1, -1, 1).expand(vertices.shape[0], -1, 3)
        vertex_normals.scatter_add_(1, indices, face_normals)
    return F.normalize(vertex_normals, dim=2, eps=1e-6)


def _weighted_chamfer(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    availability_weights: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape[0] == 0:
        return torch.zeros((), dtype=weights.dtype, device=weights.device)
    pairwise = torch.cdist(prediction, target, p=2)
    pred_to_target = pairwise.min(dim=2).values.mean(dim=1)
    target_to_pred = pairwise.min(dim=1).values.mean(dim=1)
    per_view = pred_to_target + 0.5 * target_to_pred
    per_view = per_view * availability_weights
    normalizer = torch.clamp(torch.sum(weights * availability_weights), min=1e-6)
    return torch.sum(weights * per_view) / normalizer


def _collect_observations(
    subject_dir: Path,
    mica_dir: Path,
    deca_dir: Path,
    pixel3dmm_dir: Path | None = None,
) -> tuple[list[RefinementObservation], np.ndarray | None]:
    manifest = _load_subject_manifest(subject_dir)
    observations: list[RefinementObservation] = []
    mica_stack: list[np.ndarray] = []
    mica_weights: list[float] = []

    for observation in manifest:
        image_id = _image_id_from_path(str(observation["image_path"]))
        deca_subject_dir = deca_dir / image_id
        shape_path = deca_subject_dir / "shape.npy"
        exp_path = deca_subject_dir / "exp.npy"
        pose_path = deca_subject_dir / "pose.npy"
        cam_path = deca_subject_dir / "cam.npy"
        landmarks2d_path = deca_subject_dir / "landmarks2d.npy"
        if not all(
            path.exists()
            for path in (shape_path, exp_path, pose_path, cam_path, landmarks2d_path)
        ):
            continue

        exp_init = np.load(exp_path).astype(np.float32)
        pose_init = np.load(pose_path).astype(np.float32)
        deca_landmarks2d = np.load(landmarks2d_path).astype(np.float32)
        exp_norm = float(np.linalg.norm(exp_init))
        pose_norm = float(np.linalg.norm(pose_init))
        quality_score = float(observation.get("quality_score", 1.0) or 1.0)
        mica_vertices = _load_mica_vertices(mica_dir, image_id)
        mica_method = None
        mica_confidence = None
        if mica_vertices is not None:
            mica_method, mica_confidence = _mica_confidence_from_payload(
                _load_mica_alignment_payload(mica_dir, image_id)
            )
            mica_stack.append(mica_vertices.astype(np.float32))
            mica_weights.append(float(mica_confidence if mica_confidence is not None else 1.0))

        weight = _deca_quality_weight(exp_norm, pose_norm)
        weight *= _quality_weight(quality_score)
        if mica_vertices is not None:
            weight *= 0.75 + 0.40 * float(mica_confidence if mica_confidence is not None else 1.0)

        image_width = int(observation.get("image_width", 0) or 0)
        image_height = int(observation.get("image_height", 0) or 0)
        target_contour2d_raw, contour_available = _load_target_contour(observation.get("face_contour_path"))
        fan_landmarks = observation.get("landmarks_2d")
        if contour_available and fan_landmarks is not None:
            transform = _estimate_similarity_transform(
                np.asarray(fan_landmarks, dtype=np.float32),
                deca_landmarks2d,
            )
            if transform is not None:
                target_contour2d = _apply_affine(target_contour2d_raw, transform)
            else:
                target_contour2d = np.zeros_like(target_contour2d_raw)
                contour_available = False
        else:
            target_contour2d = target_contour2d_raw

        contour_weight = 0.0
        if contour_available:
            contour_weight = _contour_reliability_weight(
                quality_score=quality_score,
                exp_norm=exp_norm,
                pose_norm=pose_norm,
                mica_confidence=mica_confidence,
            )

        uv_vertex_indices = np.empty((0,), dtype=np.int64)
        uv_points2d = np.empty((0, 2), dtype=np.float32)
        uv_confidences = np.empty((0,), dtype=np.float32)
        uv_target_normals = np.empty((0, 3), dtype=np.float32)
        uv_normal_confidences = np.empty((0,), dtype=np.float32)
        if pixel3dmm_dir is not None:
            uv_vertices_path = pixel3dmm_dir / "uv_correspondences" / f"{image_id}_vertex_indices.npy"
            uv_points_path = pixel3dmm_dir / "uv_correspondences" / f"{image_id}_points2d.npy"
            uv_confidences_path = pixel3dmm_dir / "uv_correspondences" / f"{image_id}_confidences.npy"
            uv_normals_path = pixel3dmm_dir / "uv_correspondences" / f"{image_id}_normals.npy"
            uv_normal_confidences_path = pixel3dmm_dir / "uv_correspondences" / f"{image_id}_normal_confidences.npy"
            crop_landmarks_path = pixel3dmm_dir / "preprocessed" / "landmarks" / f"{image_id}_landmarks2d.npy"
            if uv_vertices_path.exists() and uv_points_path.exists() and crop_landmarks_path.exists():
                crop_landmarks = np.load(crop_landmarks_path).astype(np.float32)
                uv_points_crop = np.load(uv_points_path).astype(np.float32)
                uv_vertices_raw = np.load(uv_vertices_path).astype(np.int64)
                uv_confidences_raw = (
                    np.load(uv_confidences_path).astype(np.float32)
                    if uv_confidences_path.exists()
                    else np.ones((uv_vertices_raw.shape[0],), dtype=np.float32)
                )
                uv_normals_raw = (
                    np.load(uv_normals_path).astype(np.float32)
                    if uv_normals_path.exists()
                    else None
                )
                uv_normal_confidences_raw = (
                    np.load(uv_normal_confidences_path).astype(np.float32)
                    if uv_normal_confidences_path.exists()
                    else None
                )
                if (
                    crop_landmarks.ndim == 2
                    and crop_landmarks.shape == deca_landmarks2d.shape
                    and uv_points_crop.ndim == 2
                    and uv_points_crop.shape[1] == 2
                    and uv_vertices_raw.ndim == 1
                    and uv_vertices_raw.shape[0] == uv_points_crop.shape[0]
                    and uv_confidences_raw.ndim == 1
                    and uv_confidences_raw.shape[0] == uv_vertices_raw.shape[0]
                ):
                    uv_transform = _estimate_similarity_transform(crop_landmarks, deca_landmarks2d)
                    if uv_transform is not None:
                        uv_vertex_indices = uv_vertices_raw
                        uv_points2d = _apply_affine(uv_points_crop, uv_transform)
                        uv_confidences = np.clip(uv_confidences_raw, 0.0, 1.0).astype(np.float32)
                        if (
                            uv_normals_raw is not None
                            and uv_normals_raw.ndim == 2
                            and uv_normals_raw.shape[0] == uv_vertices_raw.shape[0]
                            and uv_normals_raw.shape[1] == 3
                        ):
                            uv_target_normals = uv_normals_raw.astype(np.float32)
                            if (
                                uv_normal_confidences_raw is not None
                                and uv_normal_confidences_raw.ndim == 1
                                and uv_normal_confidences_raw.shape[0] == uv_vertices_raw.shape[0]
                            ):
                                uv_normal_confidences = np.clip(uv_normal_confidences_raw, 0.0, 1.0).astype(np.float32)
                            else:
                                uv_normal_confidences = uv_confidences.copy()

        observations.append(
            RefinementObservation(
                image_id=image_id,
                image_path=str(observation["image_path"]),
                view_hint=str(observation.get("view_hint", "unknown")),
                view_weight=float(weight),
                quality_score=quality_score,
                mica_available=mica_vertices is not None,
                mica_method=mica_method,
                mica_confidence=mica_confidence,
                exp_norm=exp_norm,
                pose_norm=pose_norm,
                image_width=image_width,
                image_height=image_height,
                bbox=observation.get("bbox"),
                face_mask_path=observation.get("face_mask_path"),
                face_contour_path=observation.get("face_contour_path"),
                shape_init=np.load(shape_path).astype(np.float32),
                exp_init=exp_init,
                pose_init=pose_init,
                cam_init=np.load(cam_path).astype(np.float32),
                target_landmarks2d=deca_landmarks2d,
                target_contour2d=target_contour2d,
                contour_available=contour_available,
                contour_weight=contour_weight,
                uv_vertex_indices=uv_vertex_indices,
                uv_points2d=uv_points2d,
                uv_confidences=uv_confidences,
                uv_target_normals=uv_target_normals,
                uv_normal_confidences=uv_normal_confidences,
                uv_match_count=int(uv_vertex_indices.shape[0]),
                target_canonical_mm=_load_deca_vertices(deca_dir, image_id).astype(np.float32),
                target_mesh_mm=_load_mm_vertices(deca_subject_dir / "mesh.obj"),
            )
        )

    mica_reference = None
    if mica_stack:
        mica_reference = _weighted_average(mica_stack, mica_weights)
    return observations, mica_reference


def _primary_view_id(observations: list[RefinementObservation]) -> str | None:
    if not observations:
        return None
    best_score = None
    best_image_id = None
    for item in observations:
        score = item.exp_norm + 0.5 * item.pose_norm
        if item.mica_available:
            score -= 0.25 * float(item.mica_confidence if item.mica_confidence is not None else 1.0)
        if best_score is None or score < best_score:
            best_score = score
            best_image_id = item.image_id
    return best_image_id


def _load_fusion_target(
    fusion_dir: Path,
    observations: list[RefinementObservation],
) -> np.ndarray:
    fused_vertices_path = fusion_dir / "fused_vertices.npy"
    if fused_vertices_path.exists():
        return np.load(fused_vertices_path).astype(np.float32)

    weights = _normalize_view_weights([item.view_weight for item in observations])
    stacked = np.stack([item.target_canonical_mm for item in observations], axis=0)
    return np.tensordot(weights, stacked, axes=(0, 0)).astype(np.float32)


def _weighted_mean_square(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    per_view = ((prediction - target) ** 2).mean(dim=1)
    return torch.sum(weights * per_view)


def _weighted_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    per_view = F.smooth_l1_loss(prediction, target, reduction="none")
    per_view = per_view.view(per_view.shape[0], -1).mean(dim=1)
    return torch.sum(weights * per_view)


def _loss_weights(
    num_views: int,
    has_mica_anchor: bool,
    silhouette_weight_scale: float = 0.0,
) -> dict[str, float]:
    silhouette_weight_scale = float(max(silhouette_weight_scale, 0.0))
    if num_views <= 1:
        return {
            "fusion_anchor": 3.0,
            "mica_anchor": 2.5 if has_mica_anchor else 0.0,
            "view_canonical": 1.25,
            "view_mesh": 1.35,
            "landmark": 10.0,
            "uv_dense": 1.5,
            "normal_consistency": 0.45,
            "silhouette": 0.45 * silhouette_weight_scale,
            "shape_reg": 0.05,
            "exp_reg": 0.07,
            "pose_reg": 0.05,
            "cam_reg": 0.12,
        }
    return {
        "fusion_anchor": 4.0,
        "mica_anchor": 2.0 if has_mica_anchor else 0.0,
        "view_canonical": 1.5,
        "view_mesh": 1.15,
        "landmark": 8.0,
        "uv_dense": 1.2,
        "normal_consistency": 0.25,
        "silhouette": 0.35 * silhouette_weight_scale,
        "shape_reg": 0.02,
        "exp_reg": 0.035,
        "pose_reg": 0.025,
        "cam_reg": 0.08,
    }


def _predicted_face_outline(predicted_landmarks2d: torch.Tensor) -> torch.Tensor:
    return predicted_landmarks2d[:, FACE_OUTLINE_INDICES, :]


def _compute_metrics(
    flame: Any,
    faces: torch.Tensor,
    shape_code: torch.Tensor,
    exp_code: torch.Tensor,
    pose_code: torch.Tensor,
    cam_code: torch.Tensor,
    target_fused_mm: torch.Tensor,
    target_mica_mm: torch.Tensor | None,
    target_landmarks2d: torch.Tensor,
    target_uv_vertex_indices: torch.Tensor,
    target_uv_points2d: torch.Tensor,
    uv_point_available: torch.Tensor,
    target_uv_normals: torch.Tensor,
    uv_normal_weights: torch.Tensor,
    target_contour2d: torch.Tensor,
    contour_weights: torch.Tensor,
    target_canonical_mm: torch.Tensor,
    target_mesh_mm: torch.Tensor,
    weights: torch.Tensor,
    mesh_scale_mm: float,
    reg_targets: dict[str, torch.Tensor],
    loss_weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    num_views = exp_code.shape[0]
    shape_broadcast = shape_code.expand(num_views, -1)

    canonical_verts, _, _ = flame(
        shape_params=shape_code,
        expression_params=torch.zeros((1, exp_code.shape[1]), dtype=shape_code.dtype, device=shape_code.device),
        pose_params=torch.zeros((1, pose_code.shape[1]), dtype=shape_code.dtype, device=shape_code.device),
    )
    posed_verts, predicted_landmarks2d_world, _predicted_landmarks3d = flame(
        shape_params=shape_broadcast,
        expression_params=exp_code,
        pose_params=pose_code,
    )

    predicted_landmarks2d = _batch_orth_proj(predicted_landmarks2d_world, cam_code)[:, :, :2]
    predicted_landmarks2d[:, :, 1:] = -predicted_landmarks2d[:, :, 1:]
    predicted_vertices2d = _batch_orth_proj(posed_verts, cam_code)[:, :, :2]
    predicted_vertices2d[:, :, 1:] = -predicted_vertices2d[:, :, 1:]
    predicted_outline = _predicted_face_outline(predicted_landmarks2d)

    canonical_mm = canonical_verts[0] * DECA_TO_MM_SCALE
    posed_mm = posed_verts * DECA_TO_MM_SCALE
    posed_vertex_normals = _vertex_normals(posed_verts, faces)

    normalized_canonical = canonical_mm / mesh_scale_mm
    normalized_fused = target_fused_mm / mesh_scale_mm
    normalized_target_canonical = target_canonical_mm / mesh_scale_mm
    normalized_target_mesh = target_mesh_mm / mesh_scale_mm
    normalized_posed = posed_mm / mesh_scale_mm

    metrics = {
        "fusion_anchor": F.smooth_l1_loss(normalized_canonical, normalized_fused),
        "view_canonical": _weighted_smooth_l1(
            normalized_canonical.unsqueeze(0).expand(num_views, -1, -1),
            normalized_target_canonical,
            weights,
        ),
        "view_mesh": _weighted_smooth_l1(
            normalized_posed,
            normalized_target_mesh,
            weights,
        ),
        "landmark": _weighted_smooth_l1(
            predicted_landmarks2d,
            target_landmarks2d,
            weights,
        ),
        "uv_dense": _weighted_indexed_smooth_l1(
            predicted_vertices2d,
            target_uv_vertex_indices,
            target_uv_points2d,
            uv_point_available,
            weights,
        ),
        "normal_consistency": _weighted_indexed_cosine_distance(
            posed_vertex_normals,
            target_uv_vertex_indices,
            target_uv_normals,
            uv_normal_weights,
            weights,
        ),
        "silhouette": _weighted_chamfer(
            predicted_outline,
            target_contour2d,
            weights,
            contour_weights,
        ),
        "shape_reg": F.mse_loss(shape_code, reg_targets["shape"]),
        "exp_reg": _weighted_mean_square(exp_code, reg_targets["exp"], weights),
        "pose_reg": _weighted_mean_square(pose_code, reg_targets["pose"], weights),
        "cam_reg": _weighted_mean_square(cam_code, reg_targets["cam"], weights),
    }
    if target_mica_mm is not None and loss_weights["mica_anchor"] > 0:
        metrics["mica_anchor"] = F.smooth_l1_loss(
            normalized_canonical,
            target_mica_mm / mesh_scale_mm,
        )
    else:
        metrics["mica_anchor"] = torch.zeros((), dtype=shape_code.dtype, device=shape_code.device)

    total = torch.zeros((), dtype=shape_code.dtype, device=shape_code.device)
    for key, value in metrics.items():
        total = total + loss_weights[key] * value

    outputs = {
        "canonical_mm": canonical_mm.detach(),
        "posed_mm": posed_mm.detach(),
        "landmarks2d": predicted_landmarks2d.detach(),
        "outline2d": predicted_outline.detach(),
    }
    return total, metrics, outputs


def _snapshot(metrics: dict[str, torch.Tensor], total: torch.Tensor) -> dict[str, float]:
    payload = {key: float(value.detach().cpu().item()) for key, value in metrics.items()}
    payload["total"] = float(total.detach().cpu().item())
    return payload


def run_refinement(
    subject_dir: Path,
    mica_dir: Path,
    deca_dir: Path,
    fusion_dir: Path,
    output_dir: Path,
    deca_root: Path,
    pixel3dmm_dir: Path | None = None,
    device: str = "cpu",
    warmup_steps: int = 60,
    joint_steps: int = 140,
    silhouette_weight_scale: float = 0.0,
) -> None:
    enrich_summary = enrich_subject_manifest(
        subject_dir=subject_dir,
        deca_dir=deca_dir,
        mica_dir=mica_dir,
        force=False,
        landmark_device=device,
    )
    observations, mica_reference = _collect_observations(subject_dir, mica_dir, deca_dir, pixel3dmm_dir=pixel3dmm_dir)
    if not observations:
        raise RuntimeError("Refinement requires at least one DECA observation with saved codes")
    config = RefinementConfig(
        warmup_steps=warmup_steps,
        joint_steps=joint_steps,
    )

    fusion_target_mm = _load_fusion_target(fusion_dir, observations)
    faces = _load_faces(mica_dir, deca_dir)
    weights_np = _normalize_view_weights([item.view_weight for item in observations])
    loss_weights = _loss_weights(
        len(observations),
        mica_reference is not None,
        silhouette_weight_scale=silhouette_weight_scale,
    )
    warmup_loss_weights = dict(loss_weights)
    warmup_loss_weights["normal_consistency"] = 0.0
    if pixel3dmm_dir is not None:
        warmup_loss_weights["silhouette"] = 0.0

    _add_deca_repo_to_path(deca_root)
    from decalib.models.FLAME import FLAME
    from decalib.utils.config import cfg as deca_cfg

    deca_cfg.model.flame_model_path = str((deca_root / "data" / "generic_model.pkl").resolve())
    flame = FLAME(deca_cfg.model).to(device)
    flame.eval()
    for parameter in flame.parameters():
        parameter.requires_grad_(False)

    shape_init = np.tensordot(
        weights_np,
        np.stack([item.shape_init for item in observations], axis=0),
        axes=(0, 0),
    ).astype(np.float32)
    exp_init = np.stack([item.exp_init for item in observations], axis=0).astype(np.float32)
    pose_init = np.stack([item.pose_init for item in observations], axis=0).astype(np.float32)
    cam_init = np.stack([item.cam_init for item in observations], axis=0).astype(np.float32)
    target_landmarks2d = np.stack([item.target_landmarks2d for item in observations], axis=0).astype(np.float32)
    target_contour2d = np.stack([item.target_contour2d for item in observations], axis=0).astype(np.float32)
    contour_weights = np.asarray(
        [item.contour_weight if item.contour_available else 0.0 for item in observations],
        dtype=np.float32,
    )
    max_uv_points = max((item.uv_match_count for item in observations), default=0)
    target_uv_vertex_indices = np.full((len(observations), max_uv_points), -1, dtype=np.int64)
    target_uv_points2d = np.zeros((len(observations), max_uv_points, 2), dtype=np.float32)
    uv_point_weights = np.zeros((len(observations), max_uv_points), dtype=np.float32)
    target_uv_normals = np.zeros((len(observations), max_uv_points, 3), dtype=np.float32)
    uv_normal_weights = np.zeros((len(observations), max_uv_points), dtype=np.float32)
    for index, item in enumerate(observations):
        count = item.uv_match_count
        if count <= 0:
            continue
        target_uv_vertex_indices[index, :count] = item.uv_vertex_indices.astype(np.int64)
        target_uv_points2d[index, :count] = item.uv_points2d.astype(np.float32)
        uv_point_weights[index, :count] = item.uv_confidences.astype(np.float32)
        if item.uv_target_normals.shape[0] == count:
            target_uv_normals[index, :count] = item.uv_target_normals.astype(np.float32)
            if item.uv_normal_confidences.shape[0] == count:
                uv_normal_weights[index, :count] = item.uv_normal_confidences.astype(np.float32)
            else:
                uv_normal_weights[index, :count] = item.uv_confidences.astype(np.float32)
    target_canonical_mm = np.stack([item.target_canonical_mm for item in observations], axis=0).astype(np.float32)
    target_mesh_mm = np.stack([item.target_mesh_mm for item in observations], axis=0).astype(np.float32)

    device_obj = torch.device(device)
    dtype = torch.float32
    faces_t = torch.from_numpy(faces.astype(np.int64)).to(device_obj, dtype=torch.long)
    shape_code = torch.nn.Parameter(torch.from_numpy(shape_init[None, ...]).to(device_obj, dtype=dtype))
    exp_code = torch.nn.Parameter(torch.from_numpy(exp_init).to(device_obj, dtype=dtype))
    pose_code = torch.nn.Parameter(torch.from_numpy(pose_init).to(device_obj, dtype=dtype))
    cam_code = torch.nn.Parameter(torch.from_numpy(cam_init).to(device_obj, dtype=dtype))

    target_fused_mm_t = torch.from_numpy(fusion_target_mm).to(device_obj, dtype=dtype)
    target_mica_mm_t = None
    if mica_reference is not None:
        target_mica_mm_t = torch.from_numpy(mica_reference).to(device_obj, dtype=dtype)
    target_landmarks2d_t = torch.from_numpy(target_landmarks2d).to(device_obj, dtype=dtype)
    target_uv_vertex_indices_t = torch.from_numpy(target_uv_vertex_indices).to(device_obj, dtype=torch.long)
    target_uv_points2d_t = torch.from_numpy(target_uv_points2d).to(device_obj, dtype=dtype)
    uv_point_weights_t = torch.from_numpy(uv_point_weights).to(device_obj, dtype=dtype)
    target_uv_normals_t = torch.from_numpy(target_uv_normals).to(device_obj, dtype=dtype)
    uv_normal_weights_t = torch.from_numpy(uv_normal_weights).to(device_obj, dtype=dtype)
    target_contour2d_t = torch.from_numpy(target_contour2d).to(device_obj, dtype=dtype)
    contour_weights_t = torch.from_numpy(contour_weights).to(device_obj, dtype=dtype)
    target_canonical_mm_t = torch.from_numpy(target_canonical_mm).to(device_obj, dtype=dtype)
    target_mesh_mm_t = torch.from_numpy(target_mesh_mm).to(device_obj, dtype=dtype)
    weights_t = torch.from_numpy(weights_np).to(device_obj, dtype=dtype)
    reg_targets = {
        "shape": torch.from_numpy(shape_init[None, ...]).to(device_obj, dtype=dtype),
        "exp": torch.from_numpy(exp_init).to(device_obj, dtype=dtype),
        "pose": torch.from_numpy(pose_init).to(device_obj, dtype=dtype),
        "cam": torch.from_numpy(cam_init).to(device_obj, dtype=dtype),
    }
    mesh_scale_mm = float(
        max(
            1.0,
            np.ptp(fusion_target_mm, axis=0).mean(),
        )
    )

    with torch.no_grad():
        initial_total, initial_metrics, _initial_outputs = _compute_metrics(
            flame=flame,
            faces=faces_t,
            shape_code=shape_code,
            exp_code=exp_code,
            pose_code=pose_code,
            cam_code=cam_code,
            target_fused_mm=target_fused_mm_t,
            target_mica_mm=target_mica_mm_t,
            target_landmarks2d=target_landmarks2d_t,
            target_uv_vertex_indices=target_uv_vertex_indices_t,
            target_uv_points2d=target_uv_points2d_t,
            uv_point_available=uv_point_weights_t,
            target_uv_normals=target_uv_normals_t,
            uv_normal_weights=uv_normal_weights_t,
            target_contour2d=target_contour2d_t,
            contour_weights=contour_weights_t,
            target_canonical_mm=target_canonical_mm_t,
            target_mesh_mm=target_mesh_mm_t,
            weights=weights_t,
            mesh_scale_mm=mesh_scale_mm,
            reg_targets=reg_targets,
            loss_weights=loss_weights,
        )
        initial_snapshot = _snapshot(initial_metrics, initial_total)

    best_state: dict[str, torch.Tensor] = {
        "shape": shape_code.detach().cpu().clone(),
        "exp": exp_code.detach().cpu().clone(),
        "pose": pose_code.detach().cpu().clone(),
        "cam": cam_code.detach().cpu().clone(),
    }
    best_total = float(initial_total.detach().cpu().item())
    best_step = 0

    warmup_optimizer = torch.optim.Adam([shape_code], lr=config.warmup_lr)
    for step in range(max(config.warmup_steps, 0)):
        warmup_optimizer.zero_grad(set_to_none=True)
        warmup_total, _warmup_metrics, _outputs = _compute_metrics(
            flame=flame,
            faces=faces_t,
            shape_code=shape_code,
            exp_code=exp_code.detach(),
            pose_code=pose_code.detach(),
            cam_code=cam_code.detach(),
            target_fused_mm=target_fused_mm_t,
            target_mica_mm=target_mica_mm_t,
            target_landmarks2d=target_landmarks2d_t,
            target_uv_vertex_indices=target_uv_vertex_indices_t,
            target_uv_points2d=target_uv_points2d_t,
            uv_point_available=uv_point_weights_t,
            target_uv_normals=target_uv_normals_t,
            uv_normal_weights=uv_normal_weights_t,
            target_contour2d=target_contour2d_t,
            contour_weights=contour_weights_t,
            target_canonical_mm=target_canonical_mm_t,
            target_mesh_mm=target_mesh_mm_t,
            weights=weights_t,
            mesh_scale_mm=mesh_scale_mm,
            reg_targets=reg_targets,
            loss_weights=warmup_loss_weights,
        )
        warmup_total.backward()
        warmup_optimizer.step()
        with torch.no_grad():
            selection_total, _selection_metrics, _selection_outputs = _compute_metrics(
                flame=flame,
                faces=faces_t,
                shape_code=shape_code,
                exp_code=exp_code.detach(),
                pose_code=pose_code.detach(),
                cam_code=cam_code.detach(),
                target_fused_mm=target_fused_mm_t,
                target_mica_mm=target_mica_mm_t,
                target_landmarks2d=target_landmarks2d_t,
                target_uv_vertex_indices=target_uv_vertex_indices_t,
                target_uv_points2d=target_uv_points2d_t,
                uv_point_available=uv_point_weights_t,
                target_uv_normals=target_uv_normals_t,
                uv_normal_weights=uv_normal_weights_t,
                target_contour2d=target_contour2d_t,
                contour_weights=contour_weights_t,
                target_canonical_mm=target_canonical_mm_t,
                target_mesh_mm=target_mesh_mm_t,
                weights=weights_t,
                mesh_scale_mm=mesh_scale_mm,
                reg_targets=reg_targets,
                loss_weights=loss_weights,
            )
            current_total = float(selection_total.detach().cpu().item())
            if current_total < best_total:
                best_total = current_total
                best_step = step + 1
                best_state = {
                    "shape": shape_code.detach().cpu().clone(),
                    "exp": exp_code.detach().cpu().clone(),
                    "pose": pose_code.detach().cpu().clone(),
                    "cam": cam_code.detach().cpu().clone(),
                }

    joint_optimizer = torch.optim.Adam([shape_code, exp_code, pose_code, cam_code], lr=config.joint_lr)
    total_steps = max(config.joint_steps, 0)
    for step in range(total_steps):
        joint_optimizer.zero_grad(set_to_none=True)
        total, metrics, _outputs = _compute_metrics(
            flame=flame,
            faces=faces_t,
            shape_code=shape_code,
            exp_code=exp_code,
            pose_code=pose_code,
            cam_code=cam_code,
            target_fused_mm=target_fused_mm_t,
            target_mica_mm=target_mica_mm_t,
            target_landmarks2d=target_landmarks2d_t,
            target_uv_vertex_indices=target_uv_vertex_indices_t,
            target_uv_points2d=target_uv_points2d_t,
            uv_point_available=uv_point_weights_t,
            target_uv_normals=target_uv_normals_t,
            uv_normal_weights=uv_normal_weights_t,
            target_contour2d=target_contour2d_t,
            contour_weights=contour_weights_t,
            target_canonical_mm=target_canonical_mm_t,
            target_mesh_mm=target_mesh_mm_t,
            weights=weights_t,
            mesh_scale_mm=mesh_scale_mm,
            reg_targets=reg_targets,
            loss_weights=loss_weights,
        )
        current_total = float(total.detach().cpu().item())
        if current_total < best_total:
            best_total = current_total
            best_step = config.warmup_steps + step + 1
            best_state = {
                "shape": shape_code.detach().cpu().clone(),
                "exp": exp_code.detach().cpu().clone(),
                "pose": pose_code.detach().cpu().clone(),
                "cam": cam_code.detach().cpu().clone(),
            }
        total.backward()
        joint_optimizer.step()

    with torch.no_grad():
        shape_code.copy_(best_state["shape"].to(device_obj))
        exp_code.copy_(best_state["exp"].to(device_obj))
        pose_code.copy_(best_state["pose"].to(device_obj))
        cam_code.copy_(best_state["cam"].to(device_obj))
        final_total, final_metrics, final_outputs = _compute_metrics(
            flame=flame,
            faces=faces_t,
            shape_code=shape_code,
            exp_code=exp_code,
            pose_code=pose_code,
            cam_code=cam_code,
            target_fused_mm=target_fused_mm_t,
            target_mica_mm=target_mica_mm_t,
            target_landmarks2d=target_landmarks2d_t,
            target_uv_vertex_indices=target_uv_vertex_indices_t,
            target_uv_points2d=target_uv_points2d_t,
            uv_point_available=uv_point_weights_t,
            target_uv_normals=target_uv_normals_t,
            uv_normal_weights=uv_normal_weights_t,
            target_contour2d=target_contour2d_t,
            contour_weights=contour_weights_t,
            target_canonical_mm=target_canonical_mm_t,
            target_mesh_mm=target_mesh_mm_t,
            weights=weights_t,
            mesh_scale_mm=mesh_scale_mm,
            reg_targets=reg_targets,
            loss_weights=loss_weights,
        )
        final_snapshot = _snapshot(final_metrics, final_total)

    ensure_dir(output_dir)
    canonical_mm = final_outputs["canonical_mm"].cpu().numpy().astype(np.float32)
    posed_mm = final_outputs["posed_mm"].cpu().numpy().astype(np.float32)
    predicted_landmarks2d = final_outputs["landmarks2d"].cpu().numpy().astype(np.float32)
    predicted_outline2d = final_outputs["outline2d"].cpu().numpy().astype(np.float32)

    _save_mesh(output_dir / "refined_mesh.obj", canonical_mm, faces)
    _save_mesh(output_dir / "refined_mesh.ply", canonical_mm, faces)
    _save_mesh(output_dir / "refined_canonical_mesh.obj", canonical_mm, faces)
    _save_mesh(output_dir / "refined_canonical_mesh.ply", canonical_mm, faces)
    np.save(output_dir / "refined_vertices.npy", canonical_mm)
    np.save(output_dir / "refined_shape.npy", shape_code.detach().cpu().numpy()[0])
    np.save(output_dir / "fusion_delta_mm.npy", canonical_mm - fusion_target_mm.astype(np.float32))

    views_dir = ensure_dir(output_dir / "views")
    for index, item in enumerate(observations):
        view_dir = ensure_dir(views_dir / item.image_id)
        _save_mesh(view_dir / "mesh.obj", posed_mm[index], faces)
        _save_mesh(view_dir / "mesh.ply", posed_mm[index], faces)
        _save_mesh(view_dir / "canonical_mesh.obj", canonical_mm, faces)
        _save_mesh(view_dir / "canonical_mesh.ply", canonical_mm, faces)
        np.save(view_dir / "exp.npy", exp_code.detach().cpu().numpy()[index])
        np.save(view_dir / "pose.npy", pose_code.detach().cpu().numpy()[index])
        np.save(view_dir / "cam.npy", cam_code.detach().cpu().numpy()[index])
        np.save(view_dir / "landmarks2d.npy", predicted_landmarks2d[index])
        np.save(view_dir / "outline2d.npy", predicted_outline2d[index])

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "mica_dir": str(mica_dir.resolve()),
        "deca_dir": str(deca_dir.resolve()),
        "fusion_dir": str(fusion_dir.resolve()),
        "pixel3dmm_dir": None if pixel3dmm_dir is None else str(pixel3dmm_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "mode": "single_view" if len(observations) == 1 else "multi_view",
        "num_observations": len(observations),
        "num_mica_observations": int(sum(1 for item in observations if item.mica_available)),
        "num_deca_observations": len(observations),
        "num_contour_observations": int(sum(1 for item in observations if item.contour_available)),
        "contour_weight_mean": float(np.mean([item.contour_weight for item in observations])),
        "contour_weight_max": float(np.max([item.contour_weight for item in observations])),
        "num_uv_observations": int(sum(1 for item in observations if item.uv_match_count > 0)),
        "num_uv_normal_observations": int(sum(1 for item in observations if item.uv_target_normals.size > 0)),
        "uv_match_count_mean": float(np.mean([item.uv_match_count for item in observations])),
        "uv_match_count_min": int(np.min([item.uv_match_count for item in observations])),
        "uv_confidence_mean": None
        if not any(item.uv_confidences.size > 0 for item in observations)
        else float(np.mean([float(np.mean(item.uv_confidences)) for item in observations if item.uv_confidences.size > 0])),
        "uv_confidence_min": None
        if not any(item.uv_confidences.size > 0 for item in observations)
        else float(np.min([float(np.min(item.uv_confidences)) for item in observations if item.uv_confidences.size > 0])),
        "uv_normal_confidence_mean": None
        if not any(item.uv_normal_confidences.size > 0 for item in observations)
        else float(
            np.mean(
                [float(np.mean(item.uv_normal_confidences)) for item in observations if item.uv_normal_confidences.size > 0]
            )
        ),
        "quality_score_mean": float(np.mean([item.quality_score for item in observations])),
        "quality_score_min": float(np.min([item.quality_score for item in observations])),
        "mica_confidence_mean": None
        if not any(item.mica_confidence is not None for item in observations)
        else float(np.mean([float(item.mica_confidence) for item in observations if item.mica_confidence is not None])),
        "mica_confidence_min": None
        if not any(item.mica_confidence is not None for item in observations)
        else float(np.min([float(item.mica_confidence) for item in observations if item.mica_confidence is not None])),
        "primary_view": _primary_view_id(observations),
        "optimizer": {
            "device": device,
            "warmup_steps": config.warmup_steps,
            "joint_steps": config.joint_steps,
            "warmup_lr": config.warmup_lr,
            "joint_lr": config.joint_lr,
            "best_step": best_step,
            "silhouette_weight_scale": silhouette_weight_scale,
        },
        "mesh_scale_mm": mesh_scale_mm,
        "loss_weights": loss_weights,
        "warmup_loss_weights": warmup_loss_weights,
        "manifest_enrichment": enrich_summary,
        "initial_loss": initial_snapshot,
        "final_loss": final_snapshot,
        "improvement": {
            "total_delta": final_snapshot["total"] - initial_snapshot["total"],
            "fusion_anchor_delta": final_snapshot["fusion_anchor"] - initial_snapshot["fusion_anchor"],
            "view_mesh_delta": final_snapshot["view_mesh"] - initial_snapshot["view_mesh"],
            "landmark_delta": final_snapshot["landmark"] - initial_snapshot["landmark"],
            "uv_dense_delta": final_snapshot["uv_dense"] - initial_snapshot["uv_dense"],
            "normal_consistency_delta": final_snapshot["normal_consistency"] - initial_snapshot["normal_consistency"],
            "silhouette_delta": final_snapshot["silhouette"] - initial_snapshot["silhouette"],
        },
        "observations": [item.to_dict() for item in observations],
    }
    write_json(output_dir / "refinement_summary.json", summary)
