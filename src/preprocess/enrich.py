from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import face_alignment
import numpy as np

from src.utils.io import ensure_dir, read_json, write_json

_FAN_DETECTOR_CACHE: dict[str, Any] = {}


def _image_id_from_path(path_value: str) -> str:
    return Path(path_value).stem


def _normalized_to_pixels(points: np.ndarray, width: int, height: int) -> np.ndarray:
    x = (points[:, 0] + 1.0) * 0.5 * float(max(width - 1, 1))
    y = (1.0 - (points[:, 1] + 1.0) * 0.5) * float(max(height - 1, 1))
    return np.stack([x, y], axis=1).astype(np.float32)


def _pixels_to_normalized(points: np.ndarray, width: int, height: int) -> np.ndarray:
    x = 2.0 * points[:, 0] / float(max(width - 1, 1)) - 1.0
    y = 1.0 - 2.0 * points[:, 1] / float(max(height - 1, 1))
    return np.stack([x, y], axis=1).astype(np.float32)


def _clip_bbox(x0: int, y0: int, x1: int, y1: int, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = int(np.clip(x0, 0, max(width - 1, 0)))
    y0 = int(np.clip(y0, 0, max(height - 1, 0)))
    x1 = int(np.clip(x1, x0 + 1, width))
    y1 = int(np.clip(y1, y0 + 1, height))
    return x0, y0, x1, y1


def _bbox_from_landmarks(landmarks_px: np.ndarray, width: int, height: int) -> dict[str, int]:
    mins = landmarks_px.min(axis=0)
    maxs = landmarks_px.max(axis=0)
    span = np.maximum(maxs - mins, 1.0)
    pad_x = float(span[0] * 0.18)
    pad_y = float(span[1] * 0.22)
    x0, y0, x1, y1 = _clip_bbox(
        int(np.floor(mins[0] - pad_x)),
        int(np.floor(mins[1] - pad_y)),
        int(np.ceil(maxs[0] + pad_x)),
        int(np.ceil(maxs[1] + pad_y)),
        width,
        height,
    )
    return {
        "x": x0,
        "y": y0,
        "width": x1 - x0,
        "height": y1 - y0,
    }


def _face_polygon(landmarks_px: np.ndarray) -> np.ndarray:
    jaw = landmarks_px[:17]
    brows = landmarks_px[17:27]
    polygon = np.concatenate([jaw, brows[::-1]], axis=0)
    return np.round(polygon).astype(np.int32)


def _convex_hull_mask(image_shape: tuple[int, int, int], landmarks_px: np.ndarray) -> np.ndarray:
    height, width = image_shape[:2]
    hull = cv2.convexHull(np.round(landmarks_px).astype(np.int32))
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def _fan_detector(device: str) -> Any:
    detector = _FAN_DETECTOR_CACHE.get(device)
    if detector is not None:
        return detector

    landmark_type = getattr(face_alignment.LandmarksType, "TWO_D", None)
    if landmark_type is None:
        landmark_type = face_alignment.LandmarksType._2D
    detector = face_alignment.FaceAlignment(landmark_type, flip_input=False, device=device)
    _FAN_DETECTOR_CACHE[device] = detector
    return detector


def _bbox_center_score(bbox_xyxy: np.ndarray, width: int, height: int) -> float:
    center_x = float((bbox_xyxy[0] + bbox_xyxy[2]) * 0.5)
    center_y = float((bbox_xyxy[1] + bbox_xyxy[3]) * 0.5)
    distance = float(np.hypot(center_x - width * 0.5, center_y - height * 0.5))
    diagonal = float(np.hypot(width, height))
    return float(max(0.0, 1.0 - distance / max(0.45 * diagonal, 1.0)))


def _detect_landmarks_with_fan(image: np.ndarray, device: str) -> tuple[np.ndarray, str] | None:
    height, width = image.shape[:2]
    scale = 1.0
    detection_image = image
    max_dim = max(height, width)
    if max_dim > 1024:
        scale = 1024.0 / float(max_dim)
        detection_image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    detector = _fan_detector(device)
    try:
        landmarks, landmark_scores, bboxes = detector.get_landmarks_from_image(
            detection_image,
            return_landmark_score=True,
            return_bboxes=True,
        )
    except TypeError:
        landmarks = detector.get_landmarks_from_image(detection_image)
        landmark_scores = None
        bboxes = None
    except RuntimeError:
        return None

    if not landmarks:
        return None

    detection_height, detection_width = detection_image.shape[:2]
    best_index = 0
    best_score = None
    for index, points in enumerate(landmarks):
        if points is None:
            continue
        bbox_xyxy = None
        if bboxes is not None and index < len(bboxes) and bboxes[index] is not None:
            bbox_xyxy = np.asarray(bboxes[index], dtype=np.float32)
        else:
            points_array = np.asarray(points, dtype=np.float32)
            mins = points_array.min(axis=0)
            maxs = points_array.max(axis=0)
            bbox_xyxy = np.asarray([mins[0], mins[1], maxs[0], maxs[1]], dtype=np.float32)
        area = max(1.0, float((bbox_xyxy[2] - bbox_xyxy[0]) * (bbox_xyxy[3] - bbox_xyxy[1])))
        score = area / float(max(detection_width * detection_height, 1))
        score += 0.25 * _bbox_center_score(bbox_xyxy, detection_width, detection_height)
        if landmark_scores is not None and index < len(landmark_scores) and landmark_scores[index] is not None:
            score += 0.01 * float(np.mean(np.asarray(landmark_scores[index], dtype=np.float32)))
        if best_score is None or score > best_score:
            best_score = score
            best_index = index

    points = np.asarray(landmarks[best_index], dtype=np.float32)
    if scale != 1.0:
        points = points / scale
    return points.astype(np.float32), "fan"


def _load_mica_bbox(mica_dir: Path | None, image_id: str) -> dict[str, int] | None:
    if mica_dir is None:
        return None
    alignment_path = mica_dir / image_id / "alignment.json"
    if not alignment_path.exists():
        return None
    payload = read_json(alignment_path)
    bbox_xyxy = payload.get("bbox_xyxy")
    if not isinstance(bbox_xyxy, list) or len(bbox_xyxy) != 4:
        return None
    x0, y0, x1, y1 = [int(round(float(value))) for value in bbox_xyxy]
    return {
        "x": x0,
        "y": y0,
        "width": max(1, x1 - x0),
        "height": max(1, y1 - y0),
    }


def _grabcut_face_mask(image: np.ndarray, landmarks_px: np.ndarray, bbox: dict[str, int]) -> np.ndarray:
    height, width = image.shape[:2]
    max_dim = max(height, width)
    scale = 1.0
    if max_dim > 1280:
        scale = 1280.0 / float(max_dim)
        resized = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        scaled_landmarks = landmarks_px * scale
        scaled_bbox = {
            "x": int(round(bbox["x"] * scale)),
            "y": int(round(bbox["y"] * scale)),
            "width": max(1, int(round(bbox["width"] * scale))),
            "height": max(1, int(round(bbox["height"] * scale))),
        }
        small_mask = _grabcut_face_mask(resized, scaled_landmarks.astype(np.float32), scaled_bbox)
        return cv2.resize(small_mask, (width, height), interpolation=cv2.INTER_NEAREST)

    mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)

    x0 = int(bbox["x"])
    y0 = int(bbox["y"])
    rect_w = int(bbox["width"])
    rect_h = int(bbox["height"])
    rect = (x0, y0, rect_w, rect_h)

    x1 = min(width, x0 + rect_w)
    y1 = min(height, y0 + rect_h)
    mask[y0:y1, x0:x1] = cv2.GC_PR_BGD

    polygon = _face_polygon(landmarks_px)
    cv2.fillConvexPoly(mask, polygon, cv2.GC_PR_FGD)

    hull_mask = _convex_hull_mask(image.shape, landmarks_px)
    mask[hull_mask > 0] = cv2.GC_PR_FGD

    kernel = np.ones((9, 9), dtype=np.uint8)
    inner = cv2.erode(hull_mask, kernel, iterations=1)
    mask[inner > 0] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    refined = mask.copy()
    try:
        cv2.grabCut(image, refined, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
        binary = np.where(
            (refined == cv2.GC_FGD) | (refined == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
    except cv2.error:
        binary = hull_mask

    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.GaussianBlur(binary, (0, 0), sigmaX=1.6, sigmaY=1.6)
    binary = (binary > 48).astype(np.uint8) * 255
    return binary


def _sample_contour_points(mask: np.ndarray, width: int, height: int, sample_count: int = 96) -> np.ndarray:
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((sample_count, 2), dtype=np.float32)

    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    if contour.shape[0] == 1:
        contour = np.repeat(contour, sample_count, axis=0)
        return _pixels_to_normalized(contour, width, height)

    closed = np.concatenate([contour, contour[:1]], axis=0)
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)], axis=0)
    total_length = float(cumulative[-1])
    if total_length <= 1e-6:
        repeated = np.repeat(contour[:1], sample_count, axis=0)
        return _pixels_to_normalized(repeated, width, height)

    sample_positions = np.linspace(0.0, total_length, sample_count, endpoint=False, dtype=np.float32)
    sampled = np.empty((sample_count, 2), dtype=np.float32)
    for index, position in enumerate(sample_positions):
        segment_index = int(np.searchsorted(cumulative, position, side="right") - 1)
        segment_index = min(segment_index, len(segment_lengths) - 1)
        segment_start = closed[segment_index]
        segment_end = closed[segment_index + 1]
        denom = float(segment_lengths[segment_index])
        alpha = 0.0 if denom <= 1e-6 else float((position - cumulative[segment_index]) / denom)
        sampled[index] = segment_start * (1.0 - alpha) + segment_end * alpha

    return _pixels_to_normalized(sampled, width, height)


def _estimate_quality_score(image: np.ndarray, bbox: dict[str, int]) -> tuple[float, dict[str, float]]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    sharpness = float(np.clip(np.log1p(laplacian_var) / 6.0, 0.0, 1.0))

    brightness = float(gray.mean() / 255.0)
    exposure = float(max(0.0, 1.0 - abs(brightness - 0.5) / 0.5))

    bbox_area = float(max(bbox["width"], 1) * max(bbox["height"], 1))
    frame_area = float(max(width * height, 1))
    coverage_ratio = bbox_area / frame_area
    coverage = float(np.clip((coverage_ratio - 0.04) / 0.18, 0.0, 1.0))

    center_x = float(bbox["x"] + bbox["width"] * 0.5)
    center_y = float(bbox["y"] + bbox["height"] * 0.5)
    diag = float(np.hypot(width, height))
    distance = float(np.hypot(center_x - width * 0.5, center_y - height * 0.5))
    centering = float(max(0.0, 1.0 - distance / max(0.45 * diag, 1.0)))

    quality = float(
        np.clip(
            0.42 * sharpness + 0.18 * exposure + 0.25 * coverage + 0.15 * centering,
            0.0,
            1.0,
        )
    )
    return quality, {
        "sharpness": sharpness,
        "exposure": exposure,
        "coverage": coverage,
        "centering": centering,
        "laplacian_variance": laplacian_var,
        "brightness": brightness,
    }


def enrich_subject_manifest(
    subject_dir: Path,
    deca_dir: Path,
    mica_dir: Path | None = None,
    force: bool = False,
    contour_sample_count: int = 96,
    landmark_device: str = "cpu",
) -> dict[str, Any]:
    manifest_path = subject_dir / "manifest.json"
    payload = read_json(manifest_path)
    observations = list(payload.get("observations", []))

    masks_dir = ensure_dir(subject_dir / "artifacts" / "face_masks")
    contours_dir = ensure_dir(subject_dir / "artifacts" / "face_contours")

    updated = 0
    skipped = 0
    quality_scores: list[float] = []
    summary_observations: list[dict[str, Any]] = []

    for observation in observations:
        image_id = _image_id_from_path(str(observation["image_path"]))
        image_path = Path(str(observation["image_path"]))
        deca_subject_dir = deca_dir / image_id
        landmarks_path = deca_subject_dir / "landmarks2d.npy"
        if not image_path.exists() or not landmarks_path.exists():
            skipped += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            skipped += 1
            continue

        height, width = image.shape[:2]
        landmarks_source = "fan"
        detected = _detect_landmarks_with_fan(image, landmark_device)
        if detected is not None:
            landmarks_px, landmarks_source = detected
            landmarks_norm = _pixels_to_normalized(landmarks_px, width, height)
        else:
            landmarks_source = "deca_fallback"
            landmarks_norm = np.load(landmarks_path).astype(np.float32)
            landmarks_px = _normalized_to_pixels(landmarks_norm, width, height)

        bbox = _bbox_from_landmarks(landmarks_px, width, height)
        mica_bbox = _load_mica_bbox(mica_dir, image_id)
        if mica_bbox is not None:
            bbox = {
                "x": min(bbox["x"], mica_bbox["x"]),
                "y": min(bbox["y"], mica_bbox["y"]),
                "width": max(bbox["x"] + bbox["width"], mica_bbox["x"] + mica_bbox["width"]) - min(bbox["x"], mica_bbox["x"]),
                "height": max(bbox["y"] + bbox["height"], mica_bbox["y"] + mica_bbox["height"]) - min(bbox["y"], mica_bbox["y"]),
            }

        mask_path = masks_dir / f"{image_id}_face_mask.png"
        contour_path = contours_dir / f"{image_id}_face_contour.npy"

        if force or not mask_path.exists() or not contour_path.exists():
            face_mask = _grabcut_face_mask(image, landmarks_px, bbox)
            contour = _sample_contour_points(face_mask, width, height, sample_count=contour_sample_count)
            cv2.imwrite(str(mask_path), face_mask)
            np.save(contour_path, contour.astype(np.float32))
            updated += 1
        else:
            contour = np.load(contour_path).astype(np.float32)

        quality_score, quality_components = _estimate_quality_score(image, bbox)
        quality_scores.append(quality_score)

        observation["image_width"] = int(width)
        observation["image_height"] = int(height)
        observation["bbox"] = bbox
        observation["landmarks_2d"] = landmarks_norm.astype(float).tolist()
        observation["landmarks_source"] = landmarks_source
        observation["face_mask_path"] = str(mask_path.resolve())
        observation["face_contour_path"] = str(contour_path.resolve())
        observation["quality_score"] = quality_score
        observation["quality_components"] = quality_components

        summary_observations.append(
            {
                "image_id": image_id,
                "quality_score": quality_score,
                "landmarks_source": landmarks_source,
                "face_mask_path": str(mask_path.resolve()),
                "face_contour_path": str(contour_path.resolve()),
                "bbox": bbox,
            }
        )

    payload["observations"] = observations
    payload["num_observations"] = len(observations)
    write_json(manifest_path, payload)

    summary = {
        "subject_dir": str(subject_dir.resolve()),
        "deca_dir": str(deca_dir.resolve()),
        "mica_dir": None if mica_dir is None else str(mica_dir.resolve()),
        "num_observations": len(observations),
        "num_updated_masks": updated,
        "num_skipped": skipped,
        "quality_score_mean": None if not quality_scores else float(np.mean(quality_scores)),
        "quality_score_min": None if not quality_scores else float(np.min(quality_scores)),
        "observations": summary_observations,
    }
    write_json(subject_dir / "enrichment_summary.json", summary)
    return summary
