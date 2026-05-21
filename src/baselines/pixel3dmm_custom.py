from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from src.fitting.fusion import _image_id_from_path, _load_subject_manifest
from src.preprocess.enrich import (
    _normalized_to_pixels,
    _pixels_to_normalized,
    enrich_subject_manifest,
)
from src.utils.io import ensure_dir, write_json


DEFAULT_CROP_SCALE = 1.72
DEFAULT_OUTPUT_SIZE = 512
DEFAULT_UV_DISTANCE_THRESHOLD = 0.0075
DEFAULT_MAX_UV_VERTICES = 1200
DEFAULT_MIN_UV_CONFIDENCE = 0.05
DEFAULT_MIN_NORMAL_CONFIDENCE = 0.12
NORMAL_CHANNEL_PERMUTATION = (0, 2, 1)
NORMAL_CHANNEL_SIGNS = (-1.0, -1.0, -1.0)


def _needs_manifest_enrichment(observations: list[dict[str, Any]]) -> bool:
    for observation in observations:
        if not observation.get("bbox"):
            return True
        if not observation.get("face_mask_path"):
            return True
        if not observation.get("landmarks_2d"):
            return True
    return False


def _safe_imread(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def _mask_from_path(path_value: str | None, fallback_shape: tuple[int, int]) -> np.ndarray:
    if not path_value:
        return np.zeros(fallback_shape, dtype=np.uint8)
    path = Path(path_value)
    if not path.exists():
        return np.zeros(fallback_shape, dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    return mask


def _crop_affine_from_bbox(
    bbox: dict[str, Any],
    output_size: int = DEFAULT_OUTPUT_SIZE,
    crop_scale: float = DEFAULT_CROP_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    x = float(bbox["x"])
    y = float(bbox["y"])
    width = float(max(bbox["width"], 1))
    height = float(max(bbox["height"], 1))

    crop_size = max(width, height) * float(crop_scale)
    center_x = x + 0.5 * width
    center_y = y + 0.47 * height

    scale = float(output_size) / float(max(crop_size, 1.0))
    translate_x = output_size * 0.5 - center_x * scale
    translate_y = output_size * 0.5 - center_y * scale

    original_to_crop = np.asarray(
        [
            [scale, 0.0, translate_x],
            [0.0, scale, translate_y],
        ],
        dtype=np.float32,
    )
    crop_to_original = cv2.invertAffineTransform(original_to_crop).astype(np.float32)
    return original_to_crop, crop_to_original


def _warp_image(image: np.ndarray, matrix: np.ndarray, output_size: int, is_mask: bool = False) -> np.ndarray:
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    border_value = 0 if is_mask else (0, 0, 0)
    return cv2.warpAffine(
        image,
        matrix,
        (output_size, output_size),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def _expand_segmentation(binary_mask: np.ndarray) -> np.ndarray:
    mask = (binary_mask > 32).astype(np.uint8) * 255
    kernel = np.ones((15, 15), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def _configure_pixel3dmm_imports(pixel3dmm_root: Path, preprocessed_root: Path, tracking_root: Path) -> None:
    os.environ["PIXEL3DMM_CODE_BASE"] = str(pixel3dmm_root.resolve())
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(preprocessed_root.resolve())
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(tracking_root.resolve())

    source_root = str((pixel3dmm_root / "src").resolve())
    if source_root not in sys.path:
        sys.path.insert(0, source_root)


def _checkpoint_path(env_paths: Any, prediction_type: str) -> Path:
    if prediction_type == "uv_map":
        return Path(str(env_paths.CKPT_UV_PRED))
    if prediction_type == "normals":
        return Path(str(env_paths.CKPT_N_PRED))
    raise ValueError(f"Unsupported prediction type: {prediction_type}")


def _device_for_inference(requested_device: str) -> torch.device:
    requested = requested_device.lower().strip()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def export_subject_for_pixel3dmm(
    subject_dir: Path,
    output_dir: Path,
    output_size: int = DEFAULT_OUTPUT_SIZE,
    crop_scale: float = DEFAULT_CROP_SCALE,
) -> dict[str, Any]:
    manifest = _load_subject_manifest(subject_dir)
    cropped_dir = ensure_dir(output_dir / "cropped")
    segmentation_dir = ensure_dir(output_dir / "seg_og")
    metadata_dir = ensure_dir(output_dir / "metadata")
    landmarks_dir = ensure_dir(output_dir / "landmarks")

    exported: list[dict[str, Any]] = []
    skipped = 0

    for observation in manifest:
        bbox = observation.get("bbox")
        image_path = Path(str(observation["image_path"]))
        image_id = _image_id_from_path(str(observation["image_path"]))
        if bbox is None or not image_path.exists():
            skipped += 1
            continue

        image = _safe_imread(image_path)
        image_height, image_width = image.shape[:2]
        face_mask = _mask_from_path(observation.get("face_mask_path"), (image_height, image_width))
        fan_landmarks_norm = np.asarray(observation.get("landmarks_2d", []), dtype=np.float32)

        original_to_crop, crop_to_original = _crop_affine_from_bbox(
            bbox=bbox,
            output_size=output_size,
            crop_scale=crop_scale,
        )

        crop_image = _warp_image(image, original_to_crop, output_size=output_size, is_mask=False)
        crop_mask = _warp_image(face_mask, original_to_crop, output_size=output_size, is_mask=True)
        crop_seg = _expand_segmentation(crop_mask)

        crop_landmarks_norm = None
        if fan_landmarks_norm.ndim == 2 and fan_landmarks_norm.shape[1] == 2 and fan_landmarks_norm.shape[0] > 0:
            fan_landmarks_px = _normalized_to_pixels(fan_landmarks_norm, image_width, image_height)
            crop_landmarks_px = cv2.transform(fan_landmarks_px[None, :, :], original_to_crop)[0]
            crop_landmarks_norm = _pixels_to_normalized(crop_landmarks_px, output_size, output_size)
            np.save(landmarks_dir / f"{image_id}_landmarks2d.npy", crop_landmarks_norm.astype(np.float32))

        crop_path = cropped_dir / f"{image_id}.png"
        seg_path = segmentation_dir / f"{image_id}.png"
        cv2.imwrite(str(crop_path), crop_image)
        cv2.imwrite(str(seg_path), np.where(crop_seg > 0, 2, 0).astype(np.uint8))

        metadata = {
            "image_id": image_id,
            "source_image_path": str(image_path.resolve()),
            "crop_path": str(crop_path.resolve()),
            "segmentation_path": str(seg_path.resolve()),
            "output_size": int(output_size),
            "crop_scale": float(crop_scale),
            "bbox": bbox,
            "original_to_crop": original_to_crop.astype(float).tolist(),
            "crop_to_original": crop_to_original.astype(float).tolist(),
            "crop_landmarks_path": (
                None if crop_landmarks_norm is None else str((landmarks_dir / f"{image_id}_landmarks2d.npy").resolve())
            ),
        }
        write_json(metadata_dir / f"{image_id}.json", metadata)
        exported.append(metadata)

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "output_size": int(output_size),
        "crop_scale": float(crop_scale),
        "num_exported": len(exported),
        "num_skipped": skipped,
        "observations": exported,
    }
    write_json(output_dir / "export_summary.json", summary)
    return summary


def _load_pixel3dmm_model(
    pixel3dmm_root: Path,
    preprocessed_root: Path,
    tracking_root: Path,
    prediction_type: str,
    device: torch.device,
) -> tuple[Any, Path]:
    _configure_pixel3dmm_imports(pixel3dmm_root, preprocessed_root, tracking_root)

    from pixel3dmm import env_paths
    from pixel3dmm.lightning.p3dmm_system import system as p3dmm_system

    checkpoint_path = _checkpoint_path(env_paths, prediction_type)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing Pixel3DMM checkpoint for {prediction_type}: {checkpoint_path}")

    model = p3dmm_system.load_from_checkpoint(
        str(checkpoint_path),
        strict=False,
        map_location=device,
        weights_only=False,
    )
    model = model.to(device)
    model.eval()
    return model, checkpoint_path


def _mirror_average_prediction(output: dict[str, torch.Tensor], output_mirrored: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    merged = {key: value.clone() for key, value in output.items()}

    if "uv_map" in merged and "uv_map" in output_mirrored:
        flipped_uv = torch.flip(output_mirrored["uv_map"], dims=[4])
        flipped_uv[:, :, 0, :, :] *= -1
        flipped_uv[:, :, 0, :, :] += 2 * 0.0075
        merged["uv_map"] = (merged["uv_map"] + flipped_uv) / 2

    if "normals" in merged and "normals" in output_mirrored:
        flipped_normals = torch.flip(output_mirrored["normals"], dims=[4])
        flipped_normals[:, :, 0, :, :] *= -1
        merged["normals"] = (merged["normals"] + flipped_normals) / 2

    if "normals_can" in merged and "normals_can" in output_mirrored:
        flipped_normals_can = torch.flip(output_mirrored["normals_can"], dims=[4])
        flipped_normals_can[:, :, 0, :, :] *= -1
        merged["normals_can"] = (merged["normals_can"] + flipped_normals_can) / 2

    if "disps" in merged and "disps" in output_mirrored:
        flipped_disps = torch.flip(output_mirrored["disps"], dims=[4])
        flipped_disps[:, :, 0, :, :] *= -1
        merged["disps"] = (merged["disps"] + flipped_disps) / 2

    return merged


def _prediction_to_display(prediction_type: str, tensor: torch.Tensor) -> np.ndarray:
    if prediction_type == "uv_map":
        output = torch.clamp((tensor + 1.0) / 2.0, 0.0, 1.0)
        if output.shape[0] == 2:
            zeros = torch.zeros((1, output.shape[1], output.shape[2]), dtype=output.dtype, device=output.device)
            output = torch.cat([output, zeros], dim=0)
        return (output.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)

    if prediction_type in {"normals", "normals_can"}:
        normals = tensor / (torch.norm(tensor, dim=0, keepdim=True) + 1e-8)
        normals = torch.clamp((normals + 1.0) / 2.0, 0.0, 1.0)
        normals = torch.stack([normals[0], 1.0 - normals[2], 1.0 - normals[1]], dim=0)
        return (normals.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)

    if prediction_type == "disps":
        disps = torch.clamp((tensor + 50.0) / 100.0, 0.0, 1.0)
        if disps.shape[0] == 1:
            disps = disps.repeat(3, 1, 1)
        return (disps.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)

    raise ValueError(f"Unsupported display type: {prediction_type}")


def run_pixel3dmm_predictions(
    pixel3dmm_root: Path,
    preprocessed_root: Path,
    output_dir: Path,
    prediction_types: list[str],
    device: str = "cpu",
) -> dict[str, Any]:
    inference_device = _device_for_inference(device)
    tracking_root = ensure_dir(output_dir / "tracking")
    predictions_root = ensure_dir(output_dir / "predictions")
    input_dir = preprocessed_root / "cropped"
    seg_dir = preprocessed_root / "seg_og"

    image_paths = sorted(input_dir.glob("*.png"))
    if not image_paths:
        raise RuntimeError(f"No Pixel3DMM cropped images found under {input_dir}")

    summary: dict[str, Any] = {
        "pixel3dmm_root": str(pixel3dmm_root.resolve()),
        "preprocessed_root": str(preprocessed_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": str(inference_device),
        "prediction_types": prediction_types,
        "num_images": len(image_paths),
        "checkpoints": {},
        "skipped_prediction_types": [],
        "predictions": [],
    }

    models: dict[str, Any] = {}
    for prediction_type in prediction_types:
        try:
            model, checkpoint_path = _load_pixel3dmm_model(
                pixel3dmm_root=pixel3dmm_root,
                preprocessed_root=preprocessed_root,
                tracking_root=tracking_root,
                prediction_type=prediction_type,
                device=inference_device,
            )
        except FileNotFoundError:
            summary["skipped_prediction_types"].append(
                {
                    "prediction_type": prediction_type,
                    "reason": "missing_checkpoint",
                }
            )
            continue
        models[prediction_type] = model
        summary["checkpoints"][prediction_type] = str(checkpoint_path.resolve())

    if not models:
        raise RuntimeError("No Pixel3DMM prediction checkpoints are currently available.")

    for image_path in image_paths:
        image_id = image_path.stem
        seg_path = seg_dir / f"{image_id}.png"
        if not seg_path.exists():
            continue

        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        seg = np.asarray(Image.open(seg_path), dtype=np.uint8)
        if seg.ndim == 3:
            seg = seg[..., 0]
        mask_np = (((seg == 2) | ((seg > 3) & (seg < 14))) & ~(seg == 11)).astype(np.uint8)

        rgb_t = torch.from_numpy(rgb)[None, None].float().to(inference_device)
        mask_t = torch.from_numpy(mask_np)[None, None].long().to(inference_device)
        batch = {
            "tar_rgb": rgb_t,
            "tar_msk": mask_t,
        }
        batch_mirrored = {
            "tar_rgb": torch.flip(rgb_t, dims=[3]),
            "tar_msk": torch.flip(mask_t, dims=[3]),
        }

        prediction_record: dict[str, Any] = {
            "image_id": image_id,
            "outputs": {},
        }

        for prediction_type, model in models.items():
            with torch.no_grad():
                output, _conf = model.net(batch)
                output_mirrored, _conf_mirrored = model.net(batch_mirrored)
                merged = _mirror_average_prediction(output, output_mirrored)

            prediction_keys = [prediction_type]
            if prediction_type == "normals" and "normals_can" in merged:
                prediction_keys.append("normals_can")
            if prediction_type == "uv_map" and "disps" in merged:
                prediction_keys.append("disps")

            for key in prediction_keys:
                key_dir = ensure_dir(predictions_root / key)
                raw = merged[key][0, 0].detach().cpu().float().numpy().astype(np.float32)
                np.save(key_dir / f"{image_id}.npy", raw)
                preview = _prediction_to_display(key, merged[key][0, 0].detach().cpu().float())
                Image.fromarray(preview).save(key_dir / f"{image_id}.png")
                prediction_record["outputs"][key] = {
                    "npy_path": str((key_dir / f"{image_id}.npy").resolve()),
                    "preview_path": str((key_dir / f"{image_id}.png").resolve()),
                    "shape": list(raw.shape),
                }

        summary["predictions"].append(prediction_record)

    write_json(output_dir / "prediction_summary.json", summary)
    return summary


def _load_uv_assets(pixel3dmm_root: Path) -> tuple[np.ndarray, np.ndarray]:
    assets_root = pixel3dmm_root / "assets"
    canonical_uv = np.load(assets_root / "flame_uv_coords.npy").astype(np.float32)
    canonical_uv[:, 0] = (canonical_uv[:, 0] * -1.0) + 1.0
    canonical_uv[:, 1] = (canonical_uv[:, 1] * -1.0) + 1.0
    valid_vertices = np.load(assets_root / "uv_valid_verty_noEyes_noEyeRegion_debug_wEars.npy").astype(np.int64)
    return canonical_uv, valid_vertices


def _select_vertex_subset(valid_vertices: np.ndarray, max_vertices: int | None) -> np.ndarray:
    if max_vertices is None or max_vertices <= 0 or valid_vertices.shape[0] <= max_vertices:
        return valid_vertices
    indices = np.linspace(0, valid_vertices.shape[0] - 1, max_vertices).round().astype(np.int64)
    return valid_vertices[indices]


def _distance_confidence(distances: np.ndarray, threshold: float) -> np.ndarray:
    if distances.size == 0:
        return np.empty((0,), dtype=np.float32)
    normalized = np.clip(1.0 - (distances.astype(np.float32) / max(float(threshold), 1e-6)), 0.0, 1.0)
    return normalized * normalized


def _boundary_confidence(face_mask: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    if points_xy.size == 0:
        return np.empty((0,), dtype=np.float32)
    mask_uint8 = face_mask.astype(np.uint8)
    distance_map = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    point_x = np.clip(points_xy[:, 0].astype(np.int32), 0, distance_map.shape[1] - 1)
    point_y = np.clip(points_xy[:, 1].astype(np.int32), 0, distance_map.shape[0] - 1)
    boundary_distance = distance_map[point_y, point_x].astype(np.float32)
    face_extent = float(np.sqrt(max(1, np.count_nonzero(mask_uint8))))
    boundary_scale = max(6.0, face_extent * 0.08)
    return np.clip(boundary_distance / boundary_scale, 0.0, 1.0).astype(np.float32)


def _sample_view_normals(normal_map: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    if points_xy.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    point_x = np.clip(points_xy[:, 0].astype(np.int32), 0, normal_map.shape[2] - 1)
    point_y = np.clip(points_xy[:, 1].astype(np.int32), 0, normal_map.shape[1] - 1)
    sampled = normal_map[:, point_y, point_x].T.astype(np.float32)
    sampled = sampled[:, NORMAL_CHANNEL_PERMUTATION]
    sampled = sampled * np.asarray(NORMAL_CHANNEL_SIGNS, dtype=np.float32)[None, :]
    norms = np.linalg.norm(sampled, axis=1, keepdims=True)
    return (sampled / np.clip(norms, 1e-6, None)).astype(np.float32)


def _normal_confidence(
    distance_confidence: np.ndarray,
    boundary_confidence: np.ndarray,
) -> np.ndarray:
    if distance_confidence.size == 0:
        return np.empty((0,), dtype=np.float32)
    return (
        distance_confidence.astype(np.float32)
        * np.clip(boundary_confidence.astype(np.float32), 0.0, 1.0) ** 2
    ).astype(np.float32)


def build_uv_correspondences(
    pixel3dmm_root: Path,
    preprocessed_root: Path,
    output_dir: Path,
    max_vertices: int = DEFAULT_MAX_UV_VERTICES,
    distance_threshold: float = DEFAULT_UV_DISTANCE_THRESHOLD,
    min_confidence: float = DEFAULT_MIN_UV_CONFIDENCE,
    min_normal_confidence: float = DEFAULT_MIN_NORMAL_CONFIDENCE,
) -> dict[str, Any]:
    from scipy.spatial import cKDTree

    predictions_root = output_dir / "predictions" / "uv_map"
    normals_root = output_dir / "predictions" / "normals"
    metadata_root = preprocessed_root / "metadata"
    correspondences_root = ensure_dir(output_dir / "uv_correspondences")

    canonical_uv, valid_vertices_all = _load_uv_assets(pixel3dmm_root)
    valid_vertices = _select_vertex_subset(valid_vertices_all, max_vertices=max_vertices)

    records: list[dict[str, Any]] = []
    all_match_counts: list[int] = []
    all_match_distances: list[float] = []
    all_match_confidences: list[float] = []
    all_match_normal_confidences: list[float] = []

    for uv_path in sorted(predictions_root.glob("*.npy")):
        image_id = uv_path.stem
        uv_map = np.load(uv_path).astype(np.float32)
        metadata = Path(metadata_root / f"{image_id}.json")
        if not metadata.exists():
            continue
        normals_path = normals_root / f"{image_id}.npy"
        meta_payload = {}
        with metadata.open("r", encoding="utf-8") as handle:
            import json

            meta_payload = json.load(handle)

        seg_path = Path(meta_payload["segmentation_path"])
        seg = np.asarray(Image.open(seg_path), dtype=np.uint8)
        if seg.ndim == 3:
            seg = seg[..., 0]
        face_mask = seg == 2
        valid_pred = face_mask & np.all(np.isfinite(uv_map[:2]), axis=0)
        valid_pred &= np.all(np.abs(uv_map[:2]) <= 1.2, axis=0)
        if np.count_nonzero(valid_pred) == 0:
            continue

        predicted_uv = ((uv_map[:2].transpose(1, 2, 0) + 1.0) / 2.0).astype(np.float32)
        query_uv = predicted_uv[valid_pred]
        query_uv = np.clip(query_uv, 0.0, 1.0)
        query_y, query_x = np.nonzero(valid_pred)
        query_xy = np.stack([query_x, query_y], axis=1).astype(np.float32)

        tree = cKDTree(query_uv)
        distances, nearest = tree.query(canonical_uv[valid_vertices], k=1)
        matched = distances <= float(distance_threshold)
        matched_vertices = valid_vertices[matched]
        matched_xy = query_xy[nearest[matched]]
        matched_distances = distances[matched].astype(np.float32)
        matched_distance_confidence = _distance_confidence(matched_distances, distance_threshold)
        matched_boundary_confidence = _boundary_confidence(face_mask, matched_xy)
        matched_confidence = matched_distance_confidence * (0.40 + 0.60 * matched_boundary_confidence)
        keep = matched_confidence >= float(min_confidence)
        if np.any(keep):
            matched_vertices = matched_vertices[keep]
            matched_xy = matched_xy[keep]
            matched_distances = matched_distances[keep]
            matched_distance_confidence = matched_distance_confidence[keep]
            matched_boundary_confidence = matched_boundary_confidence[keep]
            matched_confidence = matched_confidence[keep]
        if matched_confidence.size:
            order = np.argsort(-matched_confidence)
            matched_vertices = matched_vertices[order]
            matched_xy = matched_xy[order]
            matched_distances = matched_distances[order]
            matched_distance_confidence = matched_distance_confidence[order]
            matched_boundary_confidence = matched_boundary_confidence[order]
            matched_confidence = matched_confidence[order]

        match_points_norm = _pixels_to_normalized(
            matched_xy.astype(np.float32),
            predicted_uv.shape[1],
            predicted_uv.shape[0],
        )

        np.save(correspondences_root / f"{image_id}_vertex_indices.npy", matched_vertices.astype(np.int64))
        np.save(correspondences_root / f"{image_id}_points2d.npy", match_points_norm.astype(np.float32))
        np.save(correspondences_root / f"{image_id}_distances.npy", matched_distances.astype(np.float32))
        np.save(correspondences_root / f"{image_id}_confidences.npy", matched_confidence.astype(np.float32))
        matched_normals_path = None
        matched_normal_confidences_path = None
        matched_normal_confidence = np.empty((0,), dtype=np.float32)
        if normals_path.exists():
            normal_map = np.load(normals_path).astype(np.float32)
            matched_normals = _sample_view_normals(normal_map, matched_xy)
            matched_normal_confidence = _normal_confidence(
                matched_distance_confidence,
                matched_boundary_confidence,
            )
            matched_normal_confidence = np.where(
                matched_normal_confidence >= float(min_normal_confidence),
                matched_normal_confidence,
                0.0,
            ).astype(np.float32)
            matched_normals_path = correspondences_root / f"{image_id}_normals.npy"
            matched_normal_confidences_path = correspondences_root / f"{image_id}_normal_confidences.npy"
            np.save(matched_normals_path, matched_normals.astype(np.float32))
            np.save(matched_normal_confidences_path, matched_normal_confidence.astype(np.float32))

        landmarks_path = meta_payload.get("crop_landmarks_path")
        record = {
            "image_id": image_id,
            "vertex_indices_path": str((correspondences_root / f"{image_id}_vertex_indices.npy").resolve()),
            "points2d_path": str((correspondences_root / f"{image_id}_points2d.npy").resolve()),
            "distances_path": str((correspondences_root / f"{image_id}_distances.npy").resolve()),
            "confidences_path": str((correspondences_root / f"{image_id}_confidences.npy").resolve()),
            "normals_path": None if matched_normals_path is None else str(matched_normals_path.resolve()),
            "normal_confidences_path": (
                None if matched_normal_confidences_path is None else str(matched_normal_confidences_path.resolve())
            ),
            "crop_landmarks_path": landmarks_path,
            "num_matches": int(matched_vertices.shape[0]),
            "distance_mean": None if matched_distances.size == 0 else float(matched_distances.mean()),
            "distance_max": None if matched_distances.size == 0 else float(matched_distances.max()),
            "confidence_mean": None if matched_confidence.size == 0 else float(matched_confidence.mean()),
            "confidence_min": None if matched_confidence.size == 0 else float(matched_confidence.min()),
            "distance_confidence_mean": None if matched_distance_confidence.size == 0 else float(matched_distance_confidence.mean()),
            "boundary_confidence_mean": None if matched_boundary_confidence.size == 0 else float(matched_boundary_confidence.mean()),
            "normal_confidence_mean": None
            if matched_normal_confidence.size == 0
            else float(matched_normal_confidence.mean()),
            "normal_confidence_nonzero_mean": None
            if not np.any(matched_normal_confidence > 0.0)
            else float(matched_normal_confidence[matched_normal_confidence > 0.0].mean()),
            "normal_confidence_nonzero_fraction": None
            if matched_normal_confidence.size == 0
            else float(np.mean(matched_normal_confidence > 0.0)),
            "distance_threshold": float(distance_threshold),
            "min_confidence": float(min_confidence),
            "min_normal_confidence": float(min_normal_confidence),
            "normals_available": bool(matched_normals_path is not None),
        }
        records.append(record)
        all_match_counts.append(int(matched_vertices.shape[0]))
        if matched_distances.size:
            all_match_distances.append(float(matched_distances.mean()))
        if matched_confidence.size:
            all_match_confidences.append(float(matched_confidence.mean()))
        if matched_normal_confidence.size:
            all_match_normal_confidences.append(float(matched_normal_confidence.mean()))

    summary = {
        "pixel3dmm_root": str(pixel3dmm_root.resolve()),
        "preprocessed_root": str(preprocessed_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "num_images": len(records),
        "max_vertices": int(max_vertices),
        "distance_threshold": float(distance_threshold),
        "min_confidence": float(min_confidence),
        "min_normal_confidence": float(min_normal_confidence),
        "match_count_mean": None if not all_match_counts else float(np.mean(all_match_counts)),
        "match_count_min": None if not all_match_counts else int(np.min(all_match_counts)),
        "distance_mean": None if not all_match_distances else float(np.mean(all_match_distances)),
        "confidence_mean": None if not all_match_confidences else float(np.mean(all_match_confidences)),
        "normal_confidence_mean": None
        if not all_match_normal_confidences
        else float(np.mean(all_match_normal_confidences)),
        "records": records,
    }
    write_json(output_dir / "uv_correspondence_summary.json", summary)
    return summary


def run_pixel3dmm_pipeline(
    subject_dir: Path,
    pixel3dmm_root: Path,
    output_dir: Path,
    deca_dir: Path | None = None,
    mica_dir: Path | None = None,
    device: str = "cpu",
    crop_scale: float = DEFAULT_CROP_SCALE,
    output_size: int = DEFAULT_OUTPUT_SIZE,
    prediction_types: list[str] | None = None,
    uv_distance_threshold: float = DEFAULT_UV_DISTANCE_THRESHOLD,
    max_uv_vertices: int = DEFAULT_MAX_UV_VERTICES,
) -> dict[str, Any]:
    ensure_dir(output_dir)
    manifest = _load_subject_manifest(subject_dir)
    if _needs_manifest_enrichment(manifest):
        if deca_dir is None:
            raise RuntimeError("Pixel3DMM export requires an enriched manifest or a DECA directory for auto-enrichment.")
        enrich_subject_manifest(
            subject_dir=subject_dir,
            deca_dir=deca_dir,
            mica_dir=mica_dir,
            force=False,
            landmark_device=device,
        )

    preprocessed_root = ensure_dir(output_dir / "preprocessed")
    tracking_root = ensure_dir(output_dir / "tracking")

    export_summary = export_subject_for_pixel3dmm(
        subject_dir=subject_dir,
        output_dir=preprocessed_root,
        output_size=output_size,
        crop_scale=crop_scale,
    )

    requested_prediction_types = prediction_types or ["uv_map", "normals"]
    prediction_summary = run_pixel3dmm_predictions(
        pixel3dmm_root=pixel3dmm_root,
        preprocessed_root=preprocessed_root,
        output_dir=output_dir,
        prediction_types=requested_prediction_types,
        device=device,
    )

    uv_summary = None
    if "uv_map" in requested_prediction_types:
        uv_summary = build_uv_correspondences(
            pixel3dmm_root=pixel3dmm_root,
            preprocessed_root=preprocessed_root,
            output_dir=output_dir,
            max_vertices=max_uv_vertices,
            distance_threshold=uv_distance_threshold,
        )

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "pixel3dmm_root": str(pixel3dmm_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "tracking_root": str(tracking_root.resolve()),
        "device": str(_device_for_inference(device)),
        "crop_scale": float(crop_scale),
        "output_size": int(output_size),
        "prediction_types": requested_prediction_types,
        "export_summary_path": str((preprocessed_root / "export_summary.json").resolve()),
        "prediction_summary_path": str((output_dir / "prediction_summary.json").resolve()),
        "uv_summary_path": None if uv_summary is None else str((output_dir / "uv_correspondence_summary.json").resolve()),
        "export": export_summary,
        "predictions": prediction_summary,
        "uv_correspondences": uv_summary,
    }
    write_json(output_dir / "pixel3dmm_summary.json", summary)
    return summary


def _parse_prediction_types(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("At least one Pixel3DMM prediction type is required")
    return items


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Export data for Pixel3DMM and run lightweight inference.")
    parser.add_argument("--subject-dir", required=True)
    parser.add_argument("--pixel3dmm-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--deca-dir", required=False)
    parser.add_argument("--mica-dir", required=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--crop-scale", type=float, default=DEFAULT_CROP_SCALE)
    parser.add_argument("--output-size", type=int, default=DEFAULT_OUTPUT_SIZE)
    parser.add_argument("--prediction-types", default="uv_map,normals")
    parser.add_argument("--uv-distance-threshold", type=float, default=DEFAULT_UV_DISTANCE_THRESHOLD)
    parser.add_argument("--max-uv-vertices", type=int, default=DEFAULT_MAX_UV_VERTICES)
    args = parser.parse_args()

    run_pixel3dmm_pipeline(
        subject_dir=Path(args.subject_dir),
        pixel3dmm_root=Path(args.pixel3dmm_root),
        output_dir=Path(args.output_dir),
        deca_dir=None if not args.deca_dir else Path(args.deca_dir),
        mica_dir=None if not args.mica_dir else Path(args.mica_dir),
        device=args.device,
        crop_scale=args.crop_scale,
        output_size=args.output_size,
        prediction_types=_parse_prediction_types(args.prediction_types),
        uv_distance_threshold=args.uv_distance_threshold,
        max_uv_vertices=args.max_uv_vertices,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
