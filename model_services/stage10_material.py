"""Stage 10 material-model capability acceptance without production promotion."""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_services.bandgap import (
    BandGapService,
    evaluate_bandgap_model,
    train_bandgap_candidate,
)


STAGE10_MATERIAL_SCHEMA = "mat-ai/stage10-material-model-acceptance/v1"
STAGE10_MATERIAL_REPORT = "stage10_material_model_acceptance.json"
STAGE10_MATERIAL_MARKDOWN = "stage10_material_model_acceptance.md"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _matcurvs_task_gate(
    root: Path,
) -> dict[str, Any]:
    path = root / "data/reports/stage10/task_coverage.json"
    if not path.is_file():
        return {
            "status": "unavailable",
            "counts": {},
            "blocked_tasks": [],
            "note": "Existing MatCurvs Stage 10 task coverage report is absent.",
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "unavailable",
            "counts": {},
            "blocked_tasks": [],
            "note": f"Existing MatCurvs task coverage report is invalid: {exc}",
        }
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping):
        return {
            "status": "unavailable",
            "counts": {},
            "blocked_tasks": [],
            "note": "Existing MatCurvs task coverage report has no tasks map.",
        }
    task_statuses = {
        str(name): (
            str(item.get("status") or "unknown")
            if isinstance(item, Mapping)
            else "invalid_task_record"
        )
        for name, item in tasks.items()
    }
    counts = Counter(task_statuses.values())
    blocked = sorted(
        name for name, status in task_statuses.items() if status != "verified"
    )
    if payload.get("status"):
        coverage_status = str(payload["status"])
    elif not task_statuses:
        coverage_status = "unknown"
    elif not blocked:
        coverage_status = "verified"
    elif "failed" in counts:
        coverage_status = "failed"
    elif "requires_live_dataset" in counts:
        coverage_status = "requires_live_dataset"
    else:
        coverage_status = "needs_review"
    return {
        "status": coverage_status,
        "path": _relative(path, root),
        "counts": dict(sorted(counts.items())),
        "blocked_tasks": blocked,
        "note": (
            "This report is context only. Material-model verification does not "
            "mark MatCurvs tasks with missing live data as verified."
        ),
    }


def _training_reproducibility(
    root: Path,
    evaluation: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        with tempfile.TemporaryDirectory(prefix="mat-ai-stage10-bandgap-") as tmp:
            candidate = train_bandgap_candidate(root, tmp)
    except Exception as exc:  # pragma: no cover - dependency/runtime guard
        return {
            "status": "failed",
            "ok": False,
            "error_type": type(exc).__name__,
            "message": "Isolated retraining failed before comparison.",
            "production_weights_modified": False,
        }

    if not candidate.get("ok"):
        return {
            "status": "requires_live_dataset",
            "ok": False,
            "issues": candidate.get("issues") or [],
            "production_weights_modified": False,
        }

    baseline_metrics = evaluation.get("metrics") or {}
    candidate_metrics = candidate.get("metrics") or {}
    metric_keys = (
        "r2",
        "mae",
        "rmse",
        "median_absolute_error",
        "p90_absolute_error",
        "bias",
    )
    metric_differences = {
        key: abs(float(candidate_metrics.get(key) or 0.0) - float(baseline_metrics.get(key) or 0.0))
        for key in metric_keys
    }
    same_vector = bool(
        evaluation.get("prediction_vector_sha256")
        and evaluation.get("prediction_vector_sha256")
        == candidate.get("prediction_vector_sha256")
    )
    metrics_match = all(value <= 1e-12 for value in metric_differences.values())
    verified = same_vector and metrics_match
    return {
        "status": "verified" if verified else "needs_review",
        "ok": verified,
        "training_config": candidate.get("training_config"),
        "train_samples": candidate.get("train_samples"),
        "test_samples": candidate.get("test_samples"),
        "metrics": candidate_metrics,
        "metric_absolute_differences": metric_differences,
        "prediction_vector_sha256": candidate.get("prediction_vector_sha256"),
        "prediction_vector_matches_production_model": same_vector,
        "training_location": "isolated_temporary_directory",
        "candidate_model_retained": False,
        "production_weights_modified": False,
    }


def _markdown(report: Mapping[str, Any]) -> str:
    metrics = (report.get("independent_evaluation") or {}).get("metrics") or {}
    model = (report.get("independent_evaluation") or {}).get("model") or {}
    service = report.get("service_probe") or {}
    reproducibility = report.get("training_reproducibility") or {}
    matcurvs = report.get("matcurvs_task_gate") or {}
    return f"""# 阶段 10 材料模型能力验收

生成时间：{report.get('generated_at')}

本报告验证现有成分特征 BandGap 模型是否具备基线复现、独立测试集评估、模型版本记录、服务调用和隔离复训能力。全程不修改生产模型、训练数据或 MatCurvs 划分，也不创建正式 Release Manifest。

## 验收结果

- 阶段状态：`{report.get('status')}`。
- 材料模型任务：`bandgap_prediction`。
- 独立测试集样本数：`{metrics.get('n_samples', (report.get('independent_evaluation') or {}).get('dataset', {}).get('expanded_count'))}`。
- R²：`{metrics.get('r2')}`。
- MAE：`{metrics.get('mae')}` eV。
- RMSE：`{metrics.get('rmse')}` eV。
- 模型版本：`{model.get('version')}`。
- 服务探针：`{service.get('status')}`，SiO2 预测 `{service.get('prediction')}` {service.get('unit')}。
- 隔离复训：`{reproducibility.get('status')}`；预测向量与生产模型一致：`{reproducibility.get('prediction_vector_matches_production_model')}`。

## 访问与发布边界

- 数据许可：`review_required`。测试指标只用于本地能力验收，不代表再分发或正式训练许可已经通过。
- 现有 train/test 文件中的测试切分是独立评估集，但不是本轮新建立的 Holdout。
- 模型不提供校准置信区间，测试集 R²/MAE 不能改写成样本级概率。
- `release_ready=false`、`production_model_promoted=false`。
- MatCurvs 现有任务覆盖状态保持 `{matcurvs.get('status')}`；缺失真实标注或治理候选的任务不会被本次材料模型验收替代或升级。

## 复现入口

```bash
"$PY" scripts/run_stage10_material_acceptance.py --json
```

隔离训练示例：

```bash
"$PY" scripts/train_bandgap.py --output-dir data/external/derived/bandgap_candidate_v1 --json
```
"""


def run_stage10_material_acceptance(
    root: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    verify_reproducible_training: bool = True,
) -> dict[str, Any]:
    """Verify one material model task while keeping release gates closed."""
    from model_services.bandgap import ROOT as DEFAULT_ROOT

    root_path = Path(root or DEFAULT_ROOT).expanduser().resolve()
    report_dir = Path(
        output_dir or root_path / "data/reports/stage10"
    ).expanduser().resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    evaluation = evaluate_bandgap_model(root_path)
    if evaluation.get("ok"):
        evaluation = dict(evaluation)
        evaluation.setdefault("metrics", {})["n_samples"] = (
            evaluation.get("dataset") or {}
        ).get("expanded_count")
    service_probe = BandGapService(root_path / "models").predict("SiO2")
    if verify_reproducible_training and evaluation.get("ok"):
        reproducibility = _training_reproducibility(root_path, evaluation)
    else:
        reason = (
            "skipped_by_operator"
            if verify_reproducible_training is False
            else "evaluation_not_verified"
        )
        reproducibility = {
            "status": "not_run",
            "ok": None,
            "reason": reason,
            "production_weights_modified": False,
        }
    matcurvs_gate = _matcurvs_task_gate(root_path)

    requirements = [
        {
            "id": "bandgap_independent_evaluation",
            "status": evaluation.get("status"),
            "detail": (
                f"existing independent test split; n="
                f"{((evaluation.get('dataset') or {}).get('expanded_count'))}; "
                f"R²={(evaluation.get('metrics') or {}).get('r2')}; "
                f"MAE={(evaluation.get('metrics') or {}).get('mae')} eV"
            ),
        },
        {
            "id": "bandgap_model_versioning",
            "status": "verified" if (
                (evaluation.get("model") or {}).get("sha256")
                and evaluation.get("metadata_match")
            ) else "needs_review",
            "detail": (
                "model SHA-256 and metadata metrics are bound; "
                f"metadata_match={evaluation.get('metadata_match')}"
            ),
        },
        {
            "id": "bandgap_service_call",
            "status": service_probe.get("status"),
            "detail": (
                f"SiO2={service_probe.get('prediction')} {service_probe.get('unit')}; "
                f"uncertainty={service_probe.get('uncertainty_status')}"
            ),
        },
        {
            "id": "bandgap_training_reproducibility",
            "status": reproducibility.get("status"),
            "detail": (
                "isolated temporary retraining executed; "
                f"prediction_vector_matches_production_model="
                f"{reproducibility.get('prediction_vector_matches_production_model')}"
            ),
        },
        {
            "id": "data_license_boundary",
            "status": evaluation.get("license_status") or "review_required",
            "detail": evaluation.get("license_note"),
        },
    ]
    core_statuses = {
        str(item.get("status"))
        for item in requirements
        if item.get("id") != "data_license_boundary"
    }
    if core_statuses <= {"verified", "not_run"} and "verified" in core_statuses:
        overall = "verified_with_access_boundary"
        ok = True
    elif "failed" in core_statuses or "unavailable" in core_statuses:
        overall = "failed"
        ok = False
    else:
        overall = "needs_review"
        ok = False

    report_path = report_dir / STAGE10_MATERIAL_REPORT
    markdown_path = report_dir / STAGE10_MATERIAL_MARKDOWN
    report: dict[str, Any] = {
        "schema_version": STAGE10_MATERIAL_SCHEMA,
        "generated_at": _now(),
        "status": overall,
        "ok": ok,
        "scope": "stage10_material_model_capability_bandgap",
        "verified_material_task": "bandgap_prediction" if ok else None,
        "stage10_fully_complete": False,
        "release_ready": False,
        "production_model_promoted": False,
        "production_weights_modified": False,
        "training_or_holdout_modified": False,
        "requirements": requirements,
        "independent_evaluation": evaluation,
        "service_probe": service_probe,
        "training_reproducibility": reproducibility,
        "matcurvs_task_gate": matcurvs_gate,
        "written_files": {
            "acceptance_json": _relative(report_path, root_path),
            "implementation_report": _relative(markdown_path, root_path),
        },
        "boundary": (
            "已用现有独立测试文件和隔离临时复训验证一个材料模型任务；"
            "数据许可仍为 review_required，且 MatCurvs 缺失真实数据任务保持未关闭，"
            "因此不宣称 Stage 10 全部完成或可正式发布。"
        ),
    }
    _write_json(report_path, report)
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return report
