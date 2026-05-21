from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from glob import glob
from pathlib import Path

import cv2
import face_alignment
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import trimesh


def ensure_legacy_numpy_aliases() -> None:
    legacy_aliases = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": np.str_,
        "str": str,
    }
    for name, value in legacy_aliases.items():
        if not hasattr(np, name):
            setattr(np, name, value)

ARC_FACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def add_mica_repo_to_path(mica_root: Path) -> None:
    mica_root_str = str(mica_root.resolve())
    if mica_root_str not in sys.path:
        sys.path.insert(0, mica_root_str)


def get_center(bboxes: np.ndarray, image: np.ndarray) -> int:
    img_center = np.array([image.shape[1] / 2.0, image.shape[0] / 2.0], dtype=np.float32)
    best_index = 0
    best_distance = float("inf")
    for index, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox[:4]
        current_center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
        distance = float(np.linalg.norm(current_center - img_center))
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


def bbox_area(bbox: np.ndarray) -> float:
    x1, y1, x2, y2 = bbox[:4]
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def clamp_bbox(bbox: np.ndarray, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox[:4]
    x1 = float(np.clip(x1, 0, width - 1))
    y1 = float(np.clip(y1, 0, height - 1))
    x2 = float(np.clip(x2, x1 + 1, width))
    y2 = float(np.clip(y2, y1 + 1, height))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def bbox_center_score(bbox: np.ndarray, image: np.ndarray) -> float:
    height, width = image.shape[:2]
    image_center = np.array([width / 2.0, height * 0.43], dtype=np.float32)
    bbox_center = np.array([(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0], dtype=np.float32)
    distance = float(np.linalg.norm((bbox_center - image_center) / np.array([width, height], dtype=np.float32)))
    area_ratio = bbox_area(bbox) / float(width * height)
    return area_ratio * 3.0 - distance * 0.75


def compute_alignment_quality(aligned: np.ndarray) -> float:
    return float(aligned.std()) / 255.0


def build_five_point_landmarks(lmks68: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            lmks68[36:42].mean(axis=0),
            lmks68[42:48].mean(axis=0),
            lmks68[30],
            lmks68[48],
            lmks68[54],
        ],
        axis=0,
    ).astype(np.float32)


def estimate_norm(landmarks: np.ndarray, image_size: int = 112) -> np.ndarray | None:
    template = ARC_FACE_TEMPLATE.copy()
    if image_size != 112:
        template = template * (image_size / 112.0)
    matrix, _ = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)
    return matrix


def norm_crop(image: np.ndarray, landmarks: np.ndarray, image_size: int = 112) -> np.ndarray | None:
    matrix = estimate_norm(landmarks, image_size=image_size)
    if matrix is None:
        return None
    return cv2.warpAffine(image, matrix, (image_size, image_size), borderValue=0.0)


def bbox_to_five_point_landmarks(bbox: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox[:4]
    width = float(x2 - x1)
    height = float(y2 - y1)
    return np.array(
        [
            [x1 + 0.32 * width, y1 + 0.40 * height],
            [x1 + 0.68 * width, y1 + 0.40 * height],
            [x1 + 0.50 * width, y1 + 0.58 * height],
            [x1 + 0.38 * width, y1 + 0.74 * height],
            [x1 + 0.62 * width, y1 + 0.74 * height],
        ],
        dtype=np.float32,
    )


def mirrored_bbox(bbox: np.ndarray, width: int) -> np.ndarray:
    x, y, w, h = bbox[:4]
    x1 = width - (x + w)
    x2 = width - x
    return np.array([x1, y, x2, y + h], dtype=np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h
    union = bbox_area(a) + bbox_area(b) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


@dataclass
class AlignmentCandidate:
    method: str
    bbox: np.ndarray
    landmarks: np.ndarray
    detector_score: float


@dataclass
class CandidateResult:
    method: str
    bbox: np.ndarray
    detector_score: float
    selection_score: float
    aligned_image: np.ndarray
    identity: np.ndarray
    mesh_mm: np.ndarray
    kpt7_mm: np.ndarray
    kpt68_mm: np.ndarray


class FanLandmarkDetector:
    def __init__(self, device: str) -> None:
        landmark_type = getattr(face_alignment.LandmarksType, "TWO_D", None)
        if landmark_type is None:
            landmark_type = face_alignment.LandmarksType._2D
        self.detector = face_alignment.FaceAlignment(landmark_type, flip_input=False, device=device)

    def detect(self, image: np.ndarray) -> list[AlignmentCandidate]:
        lmks, _scores, detected_faces = self.detector.get_landmarks_from_image(
            image,
            return_landmark_score=True,
            return_bboxes=True,
        )
        if detected_faces is None or lmks is None:
            return []

        bboxes = np.stack(detected_faces).astype(np.float32)
        candidates: list[AlignmentCandidate] = []
        for index, points in enumerate(lmks):
            bbox = clamp_bbox(bboxes[index], image)
            candidates.append(
                AlignmentCandidate(
                    method="fan",
                    bbox=bbox,
                    landmarks=build_five_point_landmarks(points),
                    detector_score=10.0 + bbox_center_score(bbox, image),
                )
            )
        return candidates


class HaarFaceDetector:
    def __init__(self) -> None:
        cascade_root = Path(cv2.data.haarcascades)
        self.frontal = cv2.CascadeClassifier(str(cascade_root / "haarcascade_frontalface_default.xml"))
        self.profile = cv2.CascadeClassifier(str(cascade_root / "haarcascade_profileface.xml"))

    def detect(self, image: np.ndarray) -> list[AlignmentCandidate]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detections: list[AlignmentCandidate] = []

        frontal_faces = self.frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(72, 72))
        for bbox_xywh in frontal_faces:
            x, y, w, h = [float(value) for value in bbox_xywh]
            bbox = clamp_bbox(np.array([x, y, x + w, y + h], dtype=np.float32), image)
            detections.append(
                AlignmentCandidate(
                    method="haar_frontal",
                    bbox=bbox,
                    landmarks=bbox_to_five_point_landmarks(bbox),
                    detector_score=5.0 + bbox_center_score(bbox, image),
                )
            )

        profile_faces = self.profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(72, 72))
        for bbox_xywh in profile_faces:
            x, y, w, h = [float(value) for value in bbox_xywh]
            bbox = clamp_bbox(np.array([x, y, x + w, y + h], dtype=np.float32), image)
            detections.append(
                AlignmentCandidate(
                    method="haar_profile",
                    bbox=bbox,
                    landmarks=bbox_to_five_point_landmarks(bbox),
                    detector_score=4.5 + bbox_center_score(bbox, image),
                )
            )

        flipped = cv2.flip(gray, 1)
        flipped_profile_faces = self.profile.detectMultiScale(
            flipped,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(72, 72),
        )
        for bbox_xywh in flipped_profile_faces:
            bbox = mirrored_bbox(np.asarray(bbox_xywh, dtype=np.float32), gray.shape[1])
            bbox = clamp_bbox(bbox, image)
            detections.append(
                AlignmentCandidate(
                    method="haar_profile_flipped",
                    bbox=bbox,
                    landmarks=bbox_to_five_point_landmarks(bbox),
                    detector_score=4.4 + bbox_center_score(bbox, image),
                )
            )
        return detections


def arcface_blob_from_aligned(aligned_image: np.ndarray) -> np.ndarray:
    return cv2.dnn.blobFromImages(
        [aligned_image],
        1.0 / 127.5,
        (112, 112),
        (127.5, 127.5, 127.5),
        swapRB=True,
    )[0]


def aligned_to_batch(aligned_image: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    image = cv2.cvtColor(aligned_image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = cv2.resize(image, (224, 224)).transpose(2, 0, 1)
    image_tensor = torch.tensor(image, device=device)[None]

    arcface_blob = arcface_blob_from_aligned(aligned_image)
    arcface_tensor = torch.tensor(arcface_blob, device=device)[None]
    return image_tensor, arcface_tensor


def load_checkpoint(model_path: Path, mica_model: torch.nn.Module, device: str) -> None:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if "arcface" in checkpoint:
        mica_model.arcface.load_state_dict(checkpoint["arcface"])
    if "flameModel" in checkpoint:
        mica_model.flameModel.load_state_dict(checkpoint["flameModel"])


def heuristic_candidates(image: np.ndarray) -> list[AlignmentCandidate]:
    height, width = image.shape[:2]
    min_dim = float(min(width, height))
    specs = [
        ("heuristic_center", 0.50, 0.42, 0.62),
        ("heuristic_center_loose", 0.50, 0.45, 0.74),
        ("heuristic_center_tight", 0.50, 0.40, 0.52),
        ("heuristic_left", 0.42, 0.43, 0.62),
        ("heuristic_right", 0.58, 0.43, 0.62),
    ]
    candidates: list[AlignmentCandidate] = []
    for method, cx_ratio, cy_ratio, size_ratio in specs:
        size = min_dim * size_ratio
        half = size / 2.0
        bbox = np.array(
            [
                width * cx_ratio - half,
                height * cy_ratio - half,
                width * cx_ratio + half,
                height * cy_ratio + half,
            ],
            dtype=np.float32,
        )
        bbox = clamp_bbox(bbox, image)
        candidates.append(
            AlignmentCandidate(
                method=method,
                bbox=bbox,
                landmarks=bbox_to_five_point_landmarks(bbox),
                detector_score=1.5 + bbox_center_score(bbox, image),
            )
        )
    return candidates


def deduplicate_candidates(candidates: list[AlignmentCandidate]) -> list[AlignmentCandidate]:
    ordered = sorted(candidates, key=lambda item: item.detector_score, reverse=True)
    kept: list[AlignmentCandidate] = []
    for candidate in ordered:
        if any(iou(candidate.bbox, existing.bbox) > 0.7 for existing in kept):
            continue
        kept.append(candidate)
    return kept


def build_candidates(
    image: np.ndarray,
    fan_detector: FanLandmarkDetector,
    haar_detector: HaarFaceDetector,
) -> tuple[list[AlignmentCandidate], list[AlignmentCandidate]]:
    fan_candidates = deduplicate_candidates(fan_detector.detect(image))
    fallback = deduplicate_candidates(haar_detector.detect(image) + heuristic_candidates(image))
    if fan_candidates:
        return deduplicate_candidates(fan_candidates + fallback), fan_candidates
    return fallback, []


def infer_candidate(
    mica: torch.nn.Module,
    candidate: AlignmentCandidate,
    image: np.ndarray,
    device: str,
) -> CandidateResult | None:
    aligned = norm_crop(image, candidate.landmarks)
    if aligned is None or aligned.size == 0:
        return None
    if compute_alignment_quality(aligned) < 0.05:
        return None

    images, arcface = aligned_to_batch(aligned, device)
    codedict = mica.encode(images, arcface)
    opdict = mica.decode(codedict)
    meshes = opdict["pred_canonical_shape_vertices"]
    code = opdict["pred_shape_code"]
    lmk = mica.flame.compute_landmarks(meshes)

    mesh = meshes[0].detach().cpu().numpy() * 1000.0
    landmark_51 = lmk[0, 17:]
    landmark_7 = landmark_51[[19, 22, 25, 28, 16, 31, 37]]
    return CandidateResult(
        method=candidate.method,
        bbox=candidate.bbox.astype(np.float32),
        detector_score=float(candidate.detector_score),
        selection_score=0.0,
        aligned_image=aligned,
        identity=code[0].detach().cpu().numpy(),
        mesh_mm=mesh.astype(np.float32),
        kpt7_mm=(landmark_7.detach().cpu().numpy() * 1000.0).astype(np.float32),
        kpt68_mm=(lmk[0].detach().cpu().numpy() * 1000.0).astype(np.float32),
    )


def candidate_priority(method: str) -> float:
    if method == "fan":
        return 0.0
    if method == "haar_frontal":
        return 0.04
    if method.startswith("haar_profile"):
        return 0.06
    return 0.12


def choose_candidate(
    candidates: list[CandidateResult],
    reference_identity: np.ndarray | None,
) -> CandidateResult:
    if not candidates:
        raise ValueError("choose_candidate received no candidates")

    if reference_identity is None:
        best = max(
            candidates,
            key=lambda item: item.detector_score + 0.15 * compute_alignment_quality(item.aligned_image) - candidate_priority(item.method),
        )
        best.selection_score = float(
            best.detector_score + 0.15 * compute_alignment_quality(best.aligned_image) - candidate_priority(best.method)
        )
        return best

    best_score = None
    best_candidate = None
    for candidate in candidates:
        identity_distance = float(np.linalg.norm(candidate.identity - reference_identity))
        alignment_bonus = 0.03 * compute_alignment_quality(candidate.aligned_image)
        score = identity_distance + candidate_priority(candidate.method) - alignment_bonus
        if best_score is None or score < best_score:
            best_score = score
            best_candidate = candidate

    assert best_candidate is not None
    best_candidate.selection_score = float(best_score)
    return best_candidate


def save_subject_result(
    arcface_dir: Path,
    output_dir: Path,
    subject_name: str,
    faces: torch.Tensor,
    result: CandidateResult,
) -> None:
    subject_dir = output_dir / subject_name
    subject_dir.mkdir(parents=True, exist_ok=True)

    np.save(str(arcface_dir / subject_name), arcface_blob_from_aligned(result.aligned_image))
    cv2.imwrite(str(arcface_dir / f"{subject_name}.jpg"), result.aligned_image)

    trimesh.Trimesh(vertices=result.mesh_mm, faces=faces, process=False).export(subject_dir / "mesh.ply")
    trimesh.Trimesh(vertices=result.mesh_mm, faces=faces, process=False).export(subject_dir / "mesh.obj")
    np.save(subject_dir / "identity.npy", result.identity)
    np.save(subject_dir / "kpt7.npy", result.kpt7_mm)
    np.save(subject_dir / "kpt68.npy", result.kpt68_mm)
    with (subject_dir / "alignment.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": result.method,
                "bbox_xyxy": [float(value) for value in result.bbox.tolist()],
                "detector_score": result.detector_score,
                "selection_score": result.selection_score,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )


def run(args: argparse.Namespace) -> None:
    ensure_legacy_numpy_aliases()
    add_mica_repo_to_path(args.mica_root)
    from configs.config import get_cfg_defaults
    from utils import util as mica_util

    cfg = get_cfg_defaults()
    cfg.model.testing = True

    deterministic(42)

    device = args.device
    mica = mica_util.find_model_using_name(model_dir="micalib.models", model_name=cfg.model.name)(cfg, device)
    load_checkpoint(args.model_path, mica, device)
    mica.eval()

    faces = mica.flameModel.generator.faces_tensor.cpu()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arcface_dir = Path(args.arcface_dir)
    arcface_dir.mkdir(parents=True, exist_ok=True)

    fan_detector = FanLandmarkDetector(device=device)
    haar_detector = HaarFaceDetector()
    image_paths = [Path(path) for path in sorted(glob(str(Path(args.input_dir) / "*.*")))]

    accepted: list[CandidateResult] = []
    pending: list[tuple[Path, np.ndarray, list[AlignmentCandidate]]] = []

    with torch.no_grad():
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            candidates, fan_candidates = build_candidates(image, fan_detector, haar_detector)
            if not candidates:
                continue

            if fan_candidates:
                inferred = [infer_candidate(mica, candidate, image, device) for candidate in fan_candidates]
                valid = [item for item in inferred if item is not None]
                if not valid:
                    pending.append((image_path, image, candidates))
                    continue
                chosen = choose_candidate(valid, None)
                save_subject_result(arcface_dir, output_dir, image_path.stem, faces, chosen)
                accepted.append(chosen)
            else:
                pending.append((image_path, image, candidates))

        reference_identity = None
        if accepted:
            reference_identity = np.median(np.stack([item.identity for item in accepted], axis=0), axis=0).astype(np.float32)

        for image_path, image, candidates in pending:
            inferred = [infer_candidate(mica, candidate, image, device) for candidate in candidates]
            valid = [item for item in inferred if item is not None]
            if not valid:
                continue
            chosen = choose_candidate(valid, reference_identity)
            save_subject_result(arcface_dir, output_dir, image_path.stem, faces, chosen)
            accepted.append(chosen)
            reference_identity = np.median(np.stack([item.identity for item in accepted], axis=0), axis=0).astype(np.float32)

    if not accepted:
        raise RuntimeError(f"No valid faces or fallback crops succeeded under {args.input_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Custom MICA runner without insightface.")
    parser.add_argument("--mica-root", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arcface-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
