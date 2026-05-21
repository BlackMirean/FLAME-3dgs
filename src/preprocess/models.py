from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Observation:
    image_path: str
    original_path: str
    file_sha1: str
    file_size_bytes: int
    view_hint: str
    image_width: int | None = None
    image_height: int | None = None
    bbox: dict[str, Any] | None = None
    landmarks_2d: list[list[float]] | None = None
    landmarks_source: str | None = None
    face_mask_path: str | None = None
    face_contour_path: str | None = None
    head_pose_init: dict[str, float] | None = None
    quality_score: float | None = None
    quality_components: dict[str, float] | None = None
    camera_intrinsics: dict[str, Any] | None = None
    timestamp: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SubjectManifest:
    subject_id: str
    source_type: str
    observations: list[Observation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "source_type": self.source_type,
            "num_observations": len(self.observations),
            "observations": [item.to_dict() for item in self.observations],
        }
