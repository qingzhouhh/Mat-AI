"""Deterministic multi-turn context governance for the Agent chat path.

The worker receives a flat conversation list and previously sliced it to the
last eight turns.  That preserved text but lost structured intent: a later
user turn could silently contradict a material, temperature, pressure or
method constraint from an earlier turn, and long turns were truncated without
any auditable budget record.

This module keeps the runtime small and deterministic:

* extract explicit user constraints (formula, temperature, pressure, method),
  never assistant prose;
* treat an explicitly named formula as the current question's subject, while
  preserving explicit revisions and unresolved contradictions for conditions
  such as temperature, pressure, method, and evidence domain;
* compress history under an explicit character budget while retaining recent
  turns and a structured, hash-addressed summary;
* provide a compact checkpoint that lets a resumed Job verify it is using the
  same governed context and fail closed on mismatch.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping


CONTEXT_SCHEMA_VERSION = "materials-agent/context-governance/v1"
CONTEXT_CHECKPOINT_SCHEMA = "materials-agent/context-checkpoint/v1"

_PERIODIC_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al",
    "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
})

_FORMULA_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-z]?(?:\d+)?(?:[A-Z][a-z]?(?:\d+)?)+)(?![A-Za-z0-9])"
)
_ELEMENT_TOKEN = re.compile(r"[A-Z][a-z]?\d*")
_TEMPERATURE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(°C|℃|K|摄氏(?:度)?)",
    re.IGNORECASE,
)
_PRESSURE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(GPa|MPa|kPa|Pa|bar|atm)(?![A-Za-z])",
    re.IGNORECASE,
)
_METHOD = re.compile(
    r"(?<![A-Za-z0-9])(DFT|PBE|PBE0|GGA|HSE06|B3LYP)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EVIDENCE_EXPERIMENT = re.compile(
    r"(?<![A-Za-z])experiment(?:al|ally)?(?![A-Za-z])|实验(?:数据|结果|值)?",
    re.IGNORECASE,
)
_EVIDENCE_CALCULATION = re.compile(
    r"(?<![A-Za-z])DFT(?![A-Za-z])|第一性原理|计算(?:数据|结果|值)?",
    re.IGNORECASE,
)
_REVISION_MARKERS = re.compile(
    r"改为|改成|换成|改用|替换为|替代|而不是|不要|只要|仅要|仅用|只用|"
    r"修正为|更新为|现在用|现在改|instead\s+of|rather\s+than|"
    r"change\s+to|switch\s+to|use\s+only|only\s+use|updated\s+to|actually",
    re.IGNORECASE,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_sha256(value: Any) -> str:
    serialized = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _valid_formula(candidate: str) -> bool:
    tokens = _ELEMENT_TOKEN.findall(candidate)
    if len(tokens) < 2:
        return False
    elements = [re.match(r"[A-Z][a-z]?", token).group(0) for token in tokens]  # type: ignore[union-attr]
    if any(element not in _PERIODIC_ELEMENTS for element in elements):
        return False
    # Reject short all-uppercase acronyms such as CV/CO unless digits make an
    # unambiguous stoichiometric formula such as CO2.
    return bool(re.search(r"[a-z0-9]", candidate))


@dataclass(frozen=True)
class ContextConstraint:
    attribute: str
    value: str
    source_turn: int
    source_role: str = "user"

    def to_dict(self) -> dict[str, Any]:
        return {
            "attribute": self.attribute,
            "value": self.value,
            "source_turn": self.source_turn,
            "source_role": self.source_role,
        }


@dataclass
class _ConstraintState:
    attribute: str
    candidates: list[ContextConstraint]
    disputed: bool = False


def extract_constraints(text: str, *, source_turn: int) -> list[ContextConstraint]:
    """Extract explicit scalar constraints from one user message."""
    normalized = str(text or "").strip()
    if not normalized:
        return []
    constraints: list[ContextConstraint] = []
    seen: set[tuple[str, str]] = set()

    def add(attribute: str, value: str) -> None:
        value = str(value).strip()
        if not value:
            return
        key = (attribute, value.casefold())
        if key in seen:
            return
        seen.add(key)
        constraints.append(ContextConstraint(
            attribute=attribute,
            value=value,
            source_turn=source_turn,
        ))

    for match in _FORMULA_TOKEN.finditer(normalized):
        candidate = match.group(1)
        if _valid_formula(candidate):
            add("formula", candidate)

    for match in _TEMPERATURE.finditer(normalized):
        unit = match.group(2).replace("℃", "°C").replace("摄氏度", "°C").replace("摄氏", "°C")
        if unit.lower() == "k":
            unit = "K"
        add("temperature", f"{match.group(1)} {unit}")

    for match in _PRESSURE.finditer(normalized):
        unit = match.group(2)
        canonical = {
            "gpa": "GPa",
            "mpa": "MPa",
            "kpa": "kPa",
            "pa": "Pa",
            "bar": "bar",
            "atm": "atm",
        }.get(unit.lower(), unit)
        add("pressure", f"{match.group(1)} {canonical}")

    method_matches = [match.group(1).upper() for match in _METHOD.finditer(normalized)]
    if method_matches:
        add("method", method_matches[0])

    has_experiment = bool(_EVIDENCE_EXPERIMENT.search(normalized))
    has_calculation = bool(_EVIDENCE_CALCULATION.search(normalized))
    if has_experiment and not has_calculation:
        add("evidence_domain", "experiment")
    elif has_calculation and not has_experiment:
        add("evidence_domain", "calculation")
    elif has_experiment and has_calculation:
        add("evidence_domain", "experiment+calculation")
    return constraints


def _normalize_turns(
    history: Iterable[Any],
    *,
    max_turn_chars: int,
) -> tuple[list[dict[str, Any]], int]:
    turns: list[dict[str, Any]] = []
    truncated = 0
    for raw in history:
        if isinstance(raw, Mapping):
            role = str(raw.get("role") or "").strip().lower()
            content = str(raw.get("content") or "").strip()
        else:
            continue
        if role not in {"user", "assistant"} or not content:
            continue
        original_chars = len(content)
        if len(content) > max_turn_chars:
            content = content[: max(1, max_turn_chars - 1)].rstrip() + "…"
            truncated += 1
        turns.append({
            "turn_index": len(turns) + 1,
            "role": role,
            "content": content,
            "original_chars": original_chars,
            "truncated": original_chars > len(content),
        })
    return turns, truncated


def _apply_history_budget(
    turns: list[dict[str, Any]],
    *,
    max_history_turns: int,
    max_chars: int,
) -> tuple[list[dict[str, Any]], int, bool, set[int]]:
    candidates = turns[-max(1, int(max_history_turns)):]
    kept_reversed: list[dict[str, Any]] = []
    budget_truncated: set[int] = set()
    used = 0
    for turn in reversed(candidates):
        role_cost = len(turn["role"]) + 2
        content = turn["content"]
        remaining = max(0, int(max_chars) - used - role_cost)
        if remaining <= 0:
            break
        if len(content) > remaining:
            if remaining <= 1:
                break
            content = content[: remaining - 1].rstrip() + "…"
        item = dict(turn)
        item["content"] = content
        shortened = len(content) < len(turn["content"])
        item["truncated"] = bool(turn.get("truncated")) or shortened
        if shortened:
            budget_truncated.add(int(turn["turn_index"]))
        kept_reversed.append(item)
        used += role_cost + len(content)
        if shortened:
            break
    kept = list(reversed(kept_reversed))
    omitted = len(turns) - len(kept)
    return kept, omitted, bool(omitted or budget_truncated), budget_truncated


class ContextGovernanceMetrics:
    """Process-local counters for deterministic context governance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.compressed_calls = 0
        self.omitted_turns = 0
        self.truncated_turns = 0
        self.conflicts = 0
        self.superseded = 0
        self.needs_review_calls = 0
        self.checkpoint_resumed = 0
        self.checkpoint_mismatch = 0

    def record(self, governance: Mapping[str, Any]) -> None:
        summary = governance.get("summary") or {}
        with self._lock:
            self.calls += 1
            if summary.get("compressed"):
                self.compressed_calls += 1
            self.omitted_turns += int(summary.get("omitted_turn_count") or 0)
            self.truncated_turns += int(summary.get("truncated_turn_count") or 0)
            self.conflicts += len(governance.get("conflicts") or [])
            self.superseded += len(governance.get("superseded_constraints") or [])
            if governance.get("requires_review"):
                self.needs_review_calls += 1

    def record_checkpoint(self, status: str) -> None:
        with self._lock:
            if status == "resumed":
                self.checkpoint_resumed += 1
            elif status == "mismatch":
                self.checkpoint_mismatch += 1

    def reset(self) -> None:
        with self._lock:
            self.calls = 0
            self.compressed_calls = 0
            self.omitted_turns = 0
            self.truncated_turns = 0
            self.conflicts = 0
            self.superseded = 0
            self.needs_review_calls = 0
            self.checkpoint_resumed = 0
            self.checkpoint_mismatch = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": "materials-agent/context-metrics/v1",
                "calls": self.calls,
                "compressed_calls": self.compressed_calls,
                "omitted_turns": self.omitted_turns,
                "truncated_turns": self.truncated_turns,
                "conflicts_detected": self.conflicts,
                "superseded_constraints": self.superseded,
                "needs_review_calls": self.needs_review_calls,
                "checkpoint_resumed": self.checkpoint_resumed,
                "checkpoint_mismatch": self.checkpoint_mismatch,
            }


CONTEXT_METRICS = ContextGovernanceMetrics()


def govern_conversation(
    question: str,
    history: Iterable[Any] | None,
    *,
    max_history_turns: int = 8,
    max_chars: int = 6400,
    max_turn_chars: int = 1200,
    record_metrics: bool = True,
) -> dict[str, Any]:
    """Build one deterministic, auditable governed context object."""
    current = str(question or "").strip()
    history_items = list(history or [])
    normalized_turns, truncated_turns = _normalize_turns(
        history_items,
        max_turn_chars=max(64, int(max_turn_chars)),
    )
    max_history_turns = max(1, int(max_history_turns))
    max_chars = max(256, int(max_chars))
    kept_turns, omitted, compressed, budget_truncated = _apply_history_budget(
        normalized_turns,
        max_history_turns=max_history_turns,
        max_chars=max_chars,
    )

    # Extract constraints from the full user turn, before display truncation.
    # A qualifying formula or temperature beyond the history character budget
    # must still participate in conflict/revision detection.
    constraint_turns: list[tuple[int, str, list[ContextConstraint]]] = []
    accepted_index = 0
    for raw in history_items:
        if not isinstance(raw, Mapping):
            continue
        role = str(raw.get("role") or "").strip().lower()
        content = str(raw.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        accepted_index += 1
        if role == "user":
            constraint_turns.append((
                accepted_index,
                content,
                extract_constraints(content, source_turn=accepted_index),
            ))

    states: dict[str, _ConstraintState] = {}
    superseded: list[dict[str, Any]] = []

    def replace_formula_scope(
        constraints: list[ContextConstraint],
    ) -> None:
        """Make explicitly named formulas the active query subject.

        A formula identifies the object of a question, not a persistent
        experimental condition.  A later user turn that names a different
        formula therefore starts a new query subject even without wording such
        as "change to".  Multiple formulas in the same turn are a comparison,
        not a contradiction.
        """
        if not constraints:
            return
        replacement_values: list[str] = []
        replacement_keys: set[str] = set()
        for constraint in constraints:
            key = constraint.value.casefold()
            if key not in replacement_keys:
                replacement_keys.add(key)
                replacement_values.append(constraint.value)
        replacement_label = ", ".join(replacement_values)
        previous_state = states.get("formula")
        if previous_state is not None:
            for previous in previous_state.candidates:
                if previous.value.casefold() in replacement_keys:
                    continue
                superseded.append({
                    **previous.to_dict(),
                    "superseded_by": replacement_label,
                    "superseded_at_turn": constraints[0].source_turn,
                    "reason": "explicit_formula_scope_change",
                })
        states["formula"] = _ConstraintState(
            attribute="formula",
            candidates=list(constraints),
        )

    for _turn_index, turn_content, constraints in constraint_turns:
        replace_formula_scope([
            constraint
            for constraint in constraints
            if constraint.attribute == "formula"
        ])
        for constraint in constraints:
            if constraint.attribute == "formula":
                continue
            state = states.get(constraint.attribute)
            if state is None:
                states[constraint.attribute] = _ConstraintState(
                    attribute=constraint.attribute,
                    candidates=[constraint],
                )
                continue
            latest = state.candidates[-1]
            if constraint.value.casefold() == latest.value.casefold():
                state.candidates[-1] = constraint
                continue
            revision = bool(_REVISION_MARKERS.search(turn_content))
            if revision:
                for previous in state.candidates:
                    superseded.append({
                        **previous.to_dict(),
                        "superseded_by": constraint.value,
                        "superseded_at_turn": constraint.source_turn,
                        "reason": "explicit_user_revision",
                    })
                states[constraint.attribute] = _ConstraintState(
                    attribute=constraint.attribute,
                    candidates=[constraint],
                )
            else:
                state.candidates.append(constraint)
                state.disputed = True

    current_constraints = extract_constraints(
        current,
        source_turn=len(normalized_turns) + 1,
    )
    replace_formula_scope([
        constraint
        for constraint in current_constraints
        if constraint.attribute == "formula"
    ])
    for constraint in current_constraints:
        if constraint.attribute == "formula":
            continue
        state = states.get(constraint.attribute)
        if state is None:
            states[constraint.attribute] = _ConstraintState(
                attribute=constraint.attribute,
                candidates=[constraint],
            )
            continue
        latest = state.candidates[-1]
        if constraint.value.casefold() == latest.value.casefold():
            state.candidates[-1] = constraint
            continue
        revision = bool(_REVISION_MARKERS.search(current))
        if revision:
            for previous in state.candidates:
                superseded.append({
                    **previous.to_dict(),
                    "superseded_by": constraint.value,
                    "superseded_at_turn": constraint.source_turn,
                    "reason": "explicit_user_revision",
                })
            states[constraint.attribute] = _ConstraintState(
                attribute=constraint.attribute,
                candidates=[constraint],
            )
        else:
            state.candidates.append(constraint)
            state.disputed = True

    active: list[dict[str, Any]] = []
    for state in states.values():
        if state.disputed:
            continue
        if state.attribute == "formula":
            # A single user turn may name several materials for comparison.
            # Keep every explicitly selected formula rather than silently
            # letting only the last one become the active subject.
            active.extend(item.to_dict() for item in state.candidates)
        else:
            active.append(state.candidates[-1].to_dict())
    active.sort(key=lambda item: (item["attribute"], item["source_turn"]))
    conflicts = []
    for state in sorted(states.values(), key=lambda item: item.attribute):
        if not state.disputed or len(state.candidates) < 2:
            continue
        conflicts.append({
            "attribute": state.attribute,
            "candidates": [item.to_dict() for item in state.candidates],
            "resolution": "needs_review",
            "reason": "contradictory_constraint_without_explicit_revision",
        })
    superseded.sort(
        key=lambda item: (
            item["attribute"],
            item["source_turn"],
            item["superseded_at_turn"],
        )
    )

    summary_body = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "current_request_sha256": hashlib.sha256(current.encode("utf-8")).hexdigest(),
        "active_constraints": active,
        "superseded_constraints": superseded,
        "conflicts": conflicts,
        "kept_turns": [
            {
                "turn_index": turn["turn_index"],
                "role": turn["role"],
                "content": turn["content"],
            }
            for turn in kept_turns
        ],
        "omitted_turn_count": omitted,
    }
    summary_sha256 = _stable_sha256(summary_body)
    requires_review = bool(conflicts)
    normalized_truncated = {
        int(turn["turn_index"])
        for turn in normalized_turns
        if turn.get("truncated")
    }
    truncated_turn_count = len(normalized_truncated | budget_truncated)
    summary = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "turn_count_original": len(normalized_turns),
        "turn_count_kept": len(kept_turns),
        "omitted_turn_count": omitted,
        "truncated_turn_count": truncated_turn_count,
        "compressed": bool(compressed or truncated_turn_count),
        "max_history_turns": max_history_turns,
        "max_chars": max_chars,
        "max_turn_chars": max(64, int(max_turn_chars)),
        "active_constraint_count": len(active),
        "superseded_constraint_count": len(superseded),
        "conflict_count": len(conflicts),
        "requires_review": requires_review,
        "summary_sha256": summary_sha256,
        "generated_at": _now(),
    }
    governed = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "current_request_sha256": hashlib.sha256(
            current.encode("utf-8")
        ).hexdigest(),
        "history_turns": kept_turns,
        "active_constraints": active,
        "superseded_constraints": superseded,
        "conflicts": conflicts,
        "requires_review": requires_review,
        "summary": summary,
    }
    if record_metrics:
        CONTEXT_METRICS.record(governed)
    return governed


def render_context_prompt(question: str, governance: Mapping[str, Any]) -> str:
    """Render the governed history block while keeping worker markers stable."""
    current = str(question or "").strip()
    history = governance.get("history_turns") or []
    active = governance.get("active_constraints") or []
    superseded = governance.get("superseded_constraints") or []
    conflicts = governance.get("conflicts") or []
    if not history and not conflicts:
        return current

    summary = governance.get("summary") or {}
    lines = [
        "上下文治理摘要（只读审计信息，不覆盖当前用户问题；"
        f"sha256={summary.get('summary_sha256')}）：",
        f"- 状态：{'needs_review' if governance.get('requires_review') else 'ok'}",
    ]
    if active:
        rendered = "; ".join(
            f"{item.get('attribute')}={item.get('value')}"
            f"（turn {item.get('source_turn')}）"
            for item in active
        )
        lines.append(f"- 已生效约束：{rendered}")
    else:
        lines.append("- 已生效约束：无")
    if superseded:
        lines.append(
            "- 已被替代约束："
            + "; ".join(
                f"{item.get('attribute')}={item.get('value')} → "
                f"{item.get('superseded_by')}"
                for item in superseded
            )
        )
    if conflicts:
        for conflict in conflicts:
            values = " vs ".join(
                f"{candidate.get('value')}（turn {candidate.get('source_turn')}）"
                for candidate in conflict.get("candidates") or []
            )
            lines.append(
                f"- 未解决冲突：{conflict.get('attribute')}: {values}；"
                "必须进入 needs_review，不得自行择一"
            )
    if summary.get("compressed"):
        lines.append(
            "- 上下文压缩：保留 "
            f"{summary.get('turn_count_kept')}/{summary.get('turn_count_original')} 轮，"
            f"省略 {summary.get('omitted_turn_count')} 轮，"
            f"单轮截断 {summary.get('truncated_turn_count')} 轮"
        )
    lines.append("")
    if history:
        lines.append("会话历史（仅用于理解指代，不要重复回答历史问题）：")
        for turn in history:
            lines.append(f"{turn.get('role')}: {turn.get('content')}")
        lines.append("")
    lines.append("当前问题：")
    lines.append(current)
    return "\n".join(lines)


def context_checkpoint(governance: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact checkpoint; raw conversation text is not duplicated."""
    summary = governance.get("summary") or {}
    return {
        "schema_version": CONTEXT_CHECKPOINT_SCHEMA,
        "context_schema_version": governance.get("schema_version"),
        "current_request_sha256": governance.get("current_request_sha256"),
        "summary_sha256": summary.get("summary_sha256"),
        "requires_review": bool(governance.get("requires_review")),
        "conflict_count": len(governance.get("conflicts") or []),
        "compressed": bool(summary.get("compressed")),
    }


def verify_context_checkpoint(
    governance: Mapping[str, Any],
    checkpoint: Mapping[str, Any] | None,
    *,
    record_metrics: bool = True,
) -> dict[str, Any]:
    """Verify a resumed Job against the governed context it started with."""
    if not isinstance(checkpoint, Mapping):
        status = "fresh"
        resumed = False
    else:
        previous = checkpoint.get("context_governance")
        if not isinstance(previous, Mapping):
            status = "fresh"
            resumed = False
        else:
            expected = str(previous.get("summary_sha256") or "")
            actual = str((governance.get("summary") or {}).get("summary_sha256") or "")
            if expected and expected == actual:
                status = "resumed"
                resumed = True
            else:
                status = "mismatch"
                resumed = False
                if record_metrics:
                    CONTEXT_METRICS.record_checkpoint(status)
                raise ValueError(
                    "context checkpoint mismatch: input/context changed between attempts"
                )
    if record_metrics:
        CONTEXT_METRICS.record_checkpoint(status)
    return {
        "status": status,
        "resumed": resumed,
        "expected_summary_sha256": (
            str((checkpoint or {}).get("context_governance", {}).get("summary_sha256") or "")
            if isinstance(checkpoint, Mapping)
            and isinstance((checkpoint or {}).get("context_governance"), Mapping)
            else None
        ),
        "actual_summary_sha256": (
            (governance.get("summary") or {}).get("summary_sha256")
        ),
    }


__all__ = [
    "CONTEXT_CHECKPOINT_SCHEMA",
    "CONTEXT_METRICS",
    "CONTEXT_SCHEMA_VERSION",
    "ContextConstraint",
    "ContextGovernanceMetrics",
    "context_checkpoint",
    "extract_constraints",
    "govern_conversation",
    "render_context_prompt",
    "verify_context_checkpoint",
]
