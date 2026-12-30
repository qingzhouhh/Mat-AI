"""Strict WP9 real-world consistency evaluation without frozen-file drift.

The v1 implementation in :mod:`reference_benchmarks` is retained byte-for-byte
for historical benchmark reproducibility.  This v2 evaluator adds explicit
sample schema checks, unique sample IDs, image-rights evidence, hash-format
validation, agreement-reference requirements and strict boolean check values.
It still reports consistency only and never turns proxy checks into accuracy.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import re
from typing import Any


REAL_WORLD_SAMPLE_SCHEMA_V2 = (
    "mat-ai/wp9-real-world-consistency-sample/v2"
)
CONSISTENCY_EVALUATION_SCHEMA_V2 = (
    "mat-ai/wp9-consistency-evaluation/v2"
)
ALLOWED_CONSISTENCY_CHECKS = frozenset({
    "output_stability",
    "curve_continuity",
    "axis_monotonicity",
    "unit_consistency",
    "text_table_csv_numeric_consistency",
    "failure_and_needs_review_rate",
    "evidence_citation_completeness",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_FIELDS = (
    "schema_version",
    "sample_id",
    "source_kind",
    "explicit_image_rights",
    "rights_evidence_id",
    "source_pdf_or_url",
    "image_sha256",
    "consistency_checks",
    "claim_ceiling",
    "historical_holdout_reused",
)
_CLAIMS = frozenset({"agreement", "consistency_only", "heuristic_only"})


def _has_value(value: Any) -> bool:
    return value not in (None, "", [], {})


def _agreement_reference_present(record: Mapping[str, Any]) -> bool:
    reference_id = str(
        record.get("independent_numeric_reference_id") or ""
    ).strip()
    if reference_id:
        return True
    reference = record.get("independent_numeric_reference")
    if isinstance(reference, Mapping):
        return bool(reference)
    if isinstance(reference, (list, tuple)):
        return bool(reference)
    return bool(str(reference or "").strip())


def evaluate_consistency_reports_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark_root: str | Any | None = None,
) -> dict[str, Any]:
    """Aggregate strict real-world consistency records.

    ``benchmark_root`` is accepted for caller compatibility; this evaluator
    validates the supplied record payload and does not infer missing image
    rights or independent references from files.
    """
    del benchmark_root
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    accepted_record_ids: list[str] = []
    rejected: list[str] = []
    seen_sample_ids: set[str] = set()

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            rejected.append(f"records[{index}]:not_an_object")
            continue

        missing_fields = [
            field for field in _REQUIRED_FIELDS
            if not _has_value(record.get(field))
        ]
        if record.get("explicit_image_rights") is False:
            missing_fields = [field for field in missing_fields if field != "explicit_image_rights"]
        if record.get("historical_holdout_reused") is False:
            missing_fields = [field for field in missing_fields if field != "historical_holdout_reused"]
        if missing_fields:
            rejected.append(
                "records"
                f"[{index}]:missing_required_fields:{','.join(missing_fields)}"
            )
            continue
        if record.get("schema_version") != REAL_WORLD_SAMPLE_SCHEMA_V2:
            rejected.append(f"records[{index}]:schema_version_mismatch")
            continue
        if record.get("explicit_image_rights") is not True:
            rejected.append(f"records[{index}]:explicit_image_rights_not_true")
            continue
        if record.get("historical_holdout_reused") is not False:
            rejected.append(f"records[{index}]:historical_holdout_reused_not_false")
            continue

        sample_id = str(record.get("sample_id") or "").strip()
        if not sample_id:
            rejected.append(f"records[{index}]:sample_id_missing")
            continue
        if sample_id in seen_sample_ids:
            rejected.append(f"records[{index}]:duplicate_sample_id:{sample_id}")
            continue

        image_sha256 = str(record.get("image_sha256") or "").strip().lower()
        if not _SHA256_RE.fullmatch(image_sha256):
            rejected.append(f"records[{index}]:image_sha256_invalid")
            continue

        claim = str(record.get("claim_ceiling") or "")
        if claim not in _CLAIMS:
            rejected.append(f"records[{index}]:claim_ceiling_invalid")
            continue
        if claim == "agreement" and not _agreement_reference_present(record):
            rejected.append(
                "records"
                f"[{index}]:agreement_requires_independent_numeric_reference"
            )
            continue

        checks = record.get("consistency_checks")
        if isinstance(checks, (list, tuple)):
            checks = {str(key): True for key in checks}
        if not isinstance(checks, Mapping):
            rejected.append(f"records[{index}]:consistency_checks_invalid")
            continue
        if not checks:
            rejected.append(f"records[{index}]:consistency_checks_empty")
            continue

        invalid_checks: list[str] = []
        for key, value in checks.items():
            name = str(key)
            if name not in ALLOWED_CONSISTENCY_CHECKS:
                invalid_checks.append(f"unsupported_check:{name}")
                continue
            if value is not None and not isinstance(value, bool):
                invalid_checks.append(f"non_boolean_check:{name}")
        if invalid_checks:
            rejected.append(
                f"records[{index}]:invalid_consistency_checks:"
                + ",".join(invalid_checks)
            )
            continue

        seen_sample_ids.add(sample_id)
        accepted_record_ids.append(sample_id)
        for key, value in checks.items():
            name = str(key)
            if value is None:
                counts[name]["missing"] += 1
            elif value is True:
                counts[name]["pass"] += 1
            else:
                counts[name]["fail"] += 1

    metric_rates: dict[str, dict[str, Any]] = {}
    for name, bucket in sorted(counts.items()):
        total = bucket["pass"] + bucket["fail"]
        metric_rates[name] = {
            "pass": bucket["pass"],
            "fail": bucket["fail"],
            "missing": bucket["missing"],
            "denominator_evaluated": total,
            "pass_rate": bucket["pass"] / total if total else None,
        }

    return {
        "schema_version": CONSISTENCY_EVALUATION_SCHEMA_V2,
        "layer": "real_world_consistency",
        "claim_ceiling": (
            "consistency_or_heuristic_only_without_independent_reference"
        ),
        "enforced_explicit_per_image_rights": True,
        "accepted_records": len(accepted_record_ids),
        "accepted_record_ids": accepted_record_ids,
        "rejected_record_count": len(rejected),
        "rejected_records": rejected,
        "checks": metric_rates,
        "accuracy_reported": False,
        "agreement_requires_independent_numeric_reference": True,
        "historical_holdout_reused": False,
    }


__all__ = [
    "ALLOWED_CONSISTENCY_CHECKS",
    "CONSISTENCY_EVALUATION_SCHEMA_V2",
    "REAL_WORLD_SAMPLE_SCHEMA_V2",
    "evaluate_consistency_reports_v2",
]
