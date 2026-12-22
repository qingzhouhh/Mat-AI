#!/usr/bin/env python3
"""Build confidence-gated training, review and reject queues from real data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.training_data_gate import (  # noqa: E402
    DECISION_SCHEMA,
    TrainingGatePolicy,
    select_training_record,
    write_decision_bundle,
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_path(value: str | None, *, base: Path) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    for candidate in (base / path, ROOT / path):
        if candidate.exists():
            return candidate.resolve()
    return (base / path).resolve()


def _record_ref(row: dict[str, Any], *, base: Path) -> Path | None:
    for key in (
        "extraction_file",
        "prediction_file",
        "result_file",
        "label_file",
        "file",
    ):
        path = _resolve_path(
            str(row.get(key)) if row.get(key) is not None else None,
            base=base,
        )
        if path is not None:
            return path
    return None


def _iter_input_rows(input_path: Path) -> Iterator[tuple[dict[str, Any], Path | None, str | None]]:
    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        for line_number, line in enumerate(
            input_path.read_text(encoding="utf-8").splitlines(),
            1,
        ):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{input_path}:{line_number}: expected object")
            reference = _record_ref(row, base=input_path.parent)
            if reference is not None and reference.is_file():
                payload = _read_json(reference)
                if not isinstance(payload, dict):
                    raise ValueError(f"{reference}: expected JSON object")
                yield payload, reference, str(row.get("panel_id") or reference.parent.name)
            else:
                yield row, input_path, str(row.get("panel_id") or f"line-{line_number}")
        return

    payload = _read_json(input_path)
    if isinstance(payload, list):
        for index, item in enumerate(payload, 1):
            if isinstance(item, dict):
                yield item, input_path, str(item.get("panel_id") or f"item-{index}")
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        for index, item in enumerate(payload["results"], 1):
            if isinstance(item, dict):
                yield item, input_path, str(item.get("panel_id") or f"item-{index}")
    elif isinstance(payload, dict):
        yield payload, input_path, str(payload.get("panel_id") or input_path.stem)
    else:
        raise ValueError(f"{input_path}: expected JSON object or list")


def _input_records(inputs: list[Path]) -> Iterator[tuple[dict[str, Any], Path, str]]:
    seen_files: set[Path] = set()
    for input_path in inputs:
        resolved = input_path.expanduser().resolve()
        if resolved.is_dir():
            candidates = sorted(resolved.rglob("extraction.json"))
        else:
            candidates = [resolved]
        for candidate in candidates:
            if candidate in seen_files or not candidate.is_file():
                continue
            seen_files.add(candidate)
            for record, source_file, panel_id in _iter_input_rows(candidate):
                yield record, source_file or candidate, panel_id


def _failed_decision(source: Path, panel_id: str, error: Exception) -> dict[str, Any]:
    return {
        "schema_version": DECISION_SCHEMA,
        "tier": "C",
        "panel_id": panel_id,
        "source_file": str(source),
        "task_tiers": {},
        "curve_count": 0,
        "curves": [],
        "error": f"read_failed:{type(error).__name__}:{str(error)[:300]}",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Extraction JSON, JSONL manifest, result report, or directory.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-curve-confidence", type=float, default=0.90)
    parser.add_argument("--min-x-calibration-confidence", type=float, default=0.90)
    parser.add_argument("--min-count-confidence", type=float, default=0.85)
    parser.add_argument("--min-auto-k-margin", type=float, default=0.20)
    parser.add_argument("--min-label-binding-confidence", type=float, default=0.85)
    parser.add_argument("--min-assignment-margin-px", type=float, default=0.0)
    parser.add_argument("--min-curve-points", type=int, default=8)
    parser.add_argument("--min-curve-coverage", type=float, default=0.60)
    parser.add_argument("--max-bridge-residual-px", type=float, default=3.0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    policy = TrainingGatePolicy(
        min_curve_confidence=args.min_curve_confidence,
        min_x_calibration_confidence=args.min_x_calibration_confidence,
        min_count_confidence=args.min_count_confidence,
        min_auto_k_margin=args.min_auto_k_margin,
        min_label_binding_confidence=args.min_label_binding_confidence,
        min_assignment_margin_px=args.min_assignment_margin_px,
        min_curve_points=args.min_curve_points,
        min_curve_coverage=args.min_curve_coverage,
        max_bridge_residual_px=args.max_bridge_residual_px,
    )
    decisions: list[dict[str, Any]] = []
    for record, source_file, panel_id in _input_records(args.input):
        try:
            decision = select_training_record(
                record,
                source_file=str(source_file),
                panel_id=panel_id,
                policy=policy,
            )
        except Exception as exc:
            decision = _failed_decision(source_file, panel_id, exc)
        decisions.append(decision)
    summary = write_decision_bundle(decisions, args.output, policy=policy)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
