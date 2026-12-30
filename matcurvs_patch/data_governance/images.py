"""Image quality checks, content fingerprints, and duplicate grouping."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import (
    DUPLICATE_REPORT_SCHEMA,
    IMAGE_QUALITY_SCHEMA,
    sha256_file,
)


@dataclass(frozen=True)
class ImageInspection:
    image_sha256: str
    perceptual_hash: str | None
    width: int
    height: int
    readable: bool
    quality_level: str
    issues: tuple[str, ...]
    metrics: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": IMAGE_QUALITY_SCHEMA,
            "image_sha256": self.image_sha256,
            "perceptual_hash": self.perceptual_hash,
            "width": self.width,
            "height": self.height,
            "readable": self.readable,
            "quality_level": self.quality_level,
            "issues": list(self.issues),
            "metrics": dict(self.metrics),
        }


def dhash64(image: np.ndarray) -> str | None:
    """Return a deterministic 64-bit difference hash as 16 hex characters."""
    if image is None or image.size == 0:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] >= resized[:, :-1]
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming_distance_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def inspect_image(
    path: str | Path,
    *,
    min_width: int = 64,
    min_height: int = 64,
    review_width: int = 160,
    review_height: int = 120,
) -> ImageInspection:
    image_path = Path(path)
    image_hash = sha256_file(image_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return ImageInspection(
            image_sha256=image_hash,
            perceptual_hash=None,
            width=0,
            height=0,
            readable=False,
            quality_level="C",
            issues=("image_unreadable",),
            metrics={},
        )

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    standard_deviation = float(gray.std())
    median = float(np.median(gray))
    content_fraction = float(np.mean(np.abs(gray.astype(np.float32) - median) > 10.0))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bytes_per_pixel = float(image_path.stat().st_size) / max(1, width * height)
    issues: list[str] = []
    hard_issues: list[str] = []
    review_issues: list[str] = []

    if width < min_width or height < min_height:
        hard_issues.append("resolution_too_low")
    elif width < review_width or height < review_height:
        review_issues.append("low_resolution_review")
    if standard_deviation < 1.0 or content_fraction < 0.001:
        hard_issues.append("blank_or_near_blank")
    elif standard_deviation < 5.0 or content_fraction < 0.01:
        review_issues.append("low_information_content")
    if sharpness < 2.0:
        review_issues.append("blur_review")
    if bytes_per_pixel < 0.01:
        review_issues.append("compression_review")
    issues.extend(hard_issues)
    issues.extend(review_issues)
    quality_level = "C" if hard_issues else ("B" if review_issues else "A")
    return ImageInspection(
        image_sha256=image_hash,
        perceptual_hash=dhash64(image),
        width=int(width),
        height=int(height),
        readable=True,
        quality_level=quality_level,
        issues=tuple(issues),
        metrics={
            "standard_deviation": round(standard_deviation, 6),
            "content_fraction": round(content_fraction, 6),
            "laplacian_variance": round(sharpness, 6),
            "bytes_per_pixel": round(bytes_per_pixel, 6),
        },
    )


def _hash_bands(value: str) -> tuple[int, ...]:
    """Partition 64 bits into eight bands.

    With seven possible differing bits (``max_hamming=6``), the pigeonhole
    principle guarantees that two matching hashes share at least one band.
    """
    number = int(value, 16)
    return tuple((number >> shift) & 0xFF for shift in range(56, -1, -8))


def detect_duplicate_groups(
    samples: list[dict[str, Any]],
    *,
    max_hamming: int = 6,
) -> dict[str, Any]:
    """Find exact and near duplicates without deleting or merging samples."""
    exact: dict[str, list[str]] = defaultdict(list)
    for sample in samples:
        image_hash = str(sample.get("image_sha256") or "")
        if image_hash:
            exact[image_hash].append(str(sample["sample_id"]))

    exact_groups = [
        {
            "group_id": f"exact_{digest[:16]}",
            "image_sha256": digest,
            "sample_ids": sorted(sample_ids),
            "action": "retain_and_review",
        }
        for digest, sample_ids in sorted(exact.items())
        if len(sample_ids) > 1
    ]

    hash_rows: list[tuple[str, str, str]] = []
    for sample in samples:
        perceptual = sample.get("perceptual_hash")
        if isinstance(perceptual, str) and len(perceptual) == 16:
            hash_rows.append((
                str(sample["sample_id"]),
                str(sample["image_sha256"]),
                perceptual,
            ))

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (_sample_id, _sha, perceptual) in enumerate(hash_rows):
        for band_index, band in enumerate(_hash_bands(perceptual)):
            buckets[(band_index, band)].append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    for indices in buckets.values():
        for left_offset, left in enumerate(indices):
            for right in indices[left_offset + 1 :]:
                pair = (left, right) if left < right else (right, left)
                candidate_pairs.add(pair)

    parent = list(range(len(hash_rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    edges: list[dict[str, Any]] = []
    for left, right in sorted(candidate_pairs):
        left_id, left_sha, left_hash = hash_rows[left]
        right_id, right_sha, right_hash = hash_rows[right]
        if left_sha == right_sha:
            continue
        distance = hamming_distance_hex(left_hash, right_hash)
        if distance > max_hamming:
            continue
        union(left, right)
        edges.append({
            "left": left_id,
            "right": right_id,
            "hamming_distance": int(distance),
        })

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(hash_rows)):
        components[find(index)].append(index)
    near_groups = []
    for indexes in components.values():
        if len(indexes) < 2:
            continue
        sample_ids = sorted(hash_rows[index][0] for index in indexes)
        representative = min(hash_rows[index][2] for index in indexes)
        near_groups.append({
            "group_id": f"near_{representative[:16]}",
            "representative_dhash": representative,
            "sample_ids": sample_ids,
            "action": "retain_and_review",
        })

    report = {
        "schema_version": DUPLICATE_REPORT_SCHEMA,
        "policy": {
            "exact": "sha256",
            "near": "dhash64_eight_band_candidates",
            "max_hamming_distance": int(max_hamming),
            "automatic_deletion": False,
        },
        "exact_groups": exact_groups,
        "near_groups": sorted(near_groups, key=lambda item: item["group_id"]),
        "near_pairs": sorted(edges, key=lambda item: (item["left"], item["right"])),
        "counts": {
            "samples": len(samples),
            "exact_groups": len(exact_groups),
            "near_groups": len(near_groups),
            "near_pairs": len(edges),
        },
    }
    return report
