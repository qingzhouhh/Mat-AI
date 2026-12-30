"""Uncertainty/OOD review queue without automatic training feedback."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from model_services.common import now_iso, sha256_json


ACTIVE_LEARNING_SCHEMA = "mat-ai/active-learning-review-queue/v1"


def _score_value(value: Any) -> float | None:
    if isinstance(value, Mapping):
        value = value.get("value", value.get("score"))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        return None
    return numeric


def rank_review_queue(
    candidates: Sequence[Mapping[str, Any]],
    *,
    uncertainty_weight: float = 0.65,
    ood_weight: float = 0.35,
) -> dict[str, Any]:
    """Rank candidates for human review; never ingest them into training."""
    if (
        not math.isfinite(float(uncertainty_weight))
        or not math.isfinite(float(ood_weight))
        or float(uncertainty_weight) < 0
        or float(ood_weight) < 0
        or float(uncertainty_weight) + float(ood_weight) <= 0
    ):
        raise ValueError("uncertainty and OOD weights must be finite and non-negative")
    if not candidates:
        return {
            "schema_version": ACTIVE_LEARNING_SCHEMA,
            "generated_at": now_iso(),
            "status": "requires_live_dataset",
            "ok": False,
            "review_queue": [],
            "training_ingestion_allowed": False,
            "message": "没有候选样本，未生成复核队列。",
        }

    issues: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            issues.append({
                "code": "candidate_not_object",
                "index": index,
            })
            continue
        candidate_id = str(candidate.get("candidate_id") or "").strip()
        if not candidate_id:
            issues.append({
                "code": "candidate_id_missing",
                "index": index,
            })
            continue
        uncertainty_raw = candidate.get("uncertainty")
        if uncertainty_raw is None:
            uncertainty_raw = candidate.get("uncertainty_score")
        ood_raw = candidate.get("ood_score")
        uncertainty = _score_value(uncertainty_raw)
        ood = _score_value(ood_raw)
        if uncertainty_raw is not None and uncertainty is None:
            issues.append({
                "code": "uncertainty_out_of_range",
                "candidate_id": candidate_id,
            })
        if ood_raw is not None and ood is None:
            issues.append({
                "code": "ood_score_out_of_range",
                "candidate_id": candidate_id,
            })
        weighted_parts = []
        weight_sum = 0.0
        if uncertainty is not None:
            weighted_parts.append(float(uncertainty_weight) * uncertainty)
            weight_sum += float(uncertainty_weight)
        if ood is not None:
            weighted_parts.append(float(ood_weight) * ood)
            weight_sum += float(ood_weight)
        score = (
            round(sum(weighted_parts) / weight_sum, 6)
            if weight_sum > 0 else None
        )
        rows.append({
            "candidate_id": candidate_id,
            "priority_score": score,
            "priority_score_status": (
                "uncalibrated_heuristic" if score is not None else "insufficient_input"
            ),
            "uncertainty": uncertainty,
            "ood_score": ood,
            "calibrated": False,
            "requires_human_review": True,
            "training_ingestion_allowed": False,
            "license_status": candidate.get("license_status"),
            "provenance": candidate.get("source"),
            "metadata": {
                key: value
                for key, value in candidate.items()
                if key not in {
                    "uncertainty", "uncertainty_score", "ood_score",
                    "candidate_id", "source", "license_status",
                }
            },
        })

    ranked = sorted(
        (row for row in rows if row["priority_score"] is not None),
        key=lambda row: (-float(row["priority_score"]), row["candidate_id"]),
    )
    unranked = [row for row in rows if row["priority_score"] is None]
    queue = ranked + unranked
    for index, row in enumerate(queue, 1):
        row["rank"] = index if row["priority_score"] is not None else None

    return {
        "schema_version": ACTIVE_LEARNING_SCHEMA,
        "generated_at": now_iso(),
        "status": "contract_verified" if ranked else "needs_review",
        "ok": bool(ranked),
        "weights": {
            "uncertainty": float(uncertainty_weight),
            "ood": float(ood_weight),
            "calibrated": False,
        },
        "candidate_digest": sha256_json([
            {
                "candidate_id": row.get("candidate_id"),
                "uncertainty": row.get("uncertainty"),
                "ood_score": row.get("ood_score"),
            }
            for row in rows
        ]),
        "review_queue": queue,
        "ranked_count": len(ranked),
        "unranked_count": len(unranked),
        "issues": issues,
        "training_ingestion_allowed": False,
        "human_review_required": True,
        "boundary": (
            "排序仅用于安排人工复核；权重未经校准，"
            "不会自动写入训练集、Holdout 或外部数据仓库。"
        ),
    }
