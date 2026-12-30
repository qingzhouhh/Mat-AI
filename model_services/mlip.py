"""Independent MLIP service boundary and availability contract."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

from model_services.common import now_iso


MLIP_SCHEMA = "mat-ai/mlip-service-result/v1"


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


class MLIPService:
    """Expose a contract only; never fabricate an interatomic potential result."""

    REQUIRED_OUTPUTS = {
        "energy": {"unit": "eV", "shape": "scalar"},
        "forces": {"unit": "eV/A", "shape": "n_atoms x 3"},
        "stress": {"unit": "GPa", "shape": "3 x 3"},
    }

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or Path(__file__).resolve().parents[1]).resolve()
        self.model_root = self.root / "models" / "mlip"

    def availability(self) -> dict[str, Any]:
        model_files = sorted(
            path
            for path in self.model_root.rglob("*")
            if path.is_file()
        ) if self.model_root.is_dir() else []
        try:
            mace_runtime_available = importlib.util.find_spec("mace") is not None
        except (ImportError, ValueError):
            mace_runtime_available = False

        blocking_reasons: list[str] = []
        if not model_files:
            blocking_reasons.append("model_file_missing")
        if not mace_runtime_available:
            blocking_reasons.append("mace_dependency_missing")
        # This service intentionally owns only the contract.  A file and an
        # importable dependency do not prove that a weight can be loaded or
        # that energy/force/stress inference is physically consistent.
        blocking_reasons.append("live_inference_adapter_not_implemented")

        if not model_files:
            message = (
                "未发现真实 MLIP 权重，且当前服务只提供契约与物理检查清单；"
                "不会生成能量、力或应力。"
            )
        elif not mace_runtime_available:
            message = (
                "发现候选 MLIP 权重，但当前运行环境缺少 MACE 依赖，且尚未实现"
                "真实推理适配器；不会生成能量、力或应力。"
            )
        else:
            message = (
                "发现候选 MLIP 权重且 MACE 依赖可导入，但当前服务尚未实现真实加载"
                "与推理适配器；不会生成能量、力或应力。"
            )

        return {
            "schema_version": MLIP_SCHEMA,
            "generated_at": now_iso(),
            "service": "mlip",
            "status": "requires_live_model",
            "ok": False,
            "model_asset_present": bool(model_files),
            "runtime_dependency": "mace",
            "runtime_dependency_available": mace_runtime_available,
            "live_inference_available": False,
            "model_files": [
                str(path.relative_to(self.root)) for path in model_files
            ],
            "blocking_reasons": blocking_reasons,
            "message": message,
            "required_outputs": self.REQUIRED_OUTPUTS,
            "required_checks": [
                "finite_energy_forces_stress",
                "force_shape_equals_atoms_by_3",
                "stress_shape_equals_3_by_3",
                "periodic_cell_consistency",
                "energy_force_sign_and_units",
                "domain_coverage_for_all_species",
                "out_of_domain_detection",
            ],
            "physics_boundary": {
                "energy_force_relation": "F_i = -dE/dr_i",
                "stress_units": "GPa",
                "result_is_experimental_measurement": False,
            },
        }

    def evaluate(self, request: dict[str, Any]) -> dict[str, Any]:
        availability = self.availability()
        availability["request_summary"] = {
            "has_structure": bool(request.get("structure")),
            "requested_outputs": sorted(
                key for key in ("energy", "forces", "stress")
                if request.get(key, True)
            ),
        }
        availability["prediction"] = None
        availability["review_required"] = True
        return availability

    def validate_provider_output(
        self,
        prediction: dict[str, Any],
        *,
        atom_count: int,
    ) -> dict[str, Any]:
        """Validate the numerical contract without claiming model accuracy."""
        issues: list[dict[str, Any]] = []
        energy = prediction.get("energy")
        forces = prediction.get("forces")
        stress = prediction.get("stress")
        if not _finite_number(energy):
            issues.append({"code": "energy_not_finite_scalar"})
        if not (
            isinstance(forces, list)
            and len(forces) == int(atom_count)
            and all(
                isinstance(row, list)
                and len(row) == 3
                and all(_finite_number(value) for value in row)
                for row in forces
            )
        ):
            issues.append({"code": "forces_invalid_shape_or_values"})
        if not (
            isinstance(stress, list)
            and len(stress) == 3
            and all(
                isinstance(row, list)
                and len(row) == 3
                and all(_finite_number(value) for value in row)
                for row in stress
            )
        ):
            issues.append({"code": "stress_invalid_shape_or_values"})
        units = prediction.get("units")
        if not isinstance(units, dict):
            units = {}
        expected_units = {
            "energy": "eV",
            "forces": "eV/A",
            "stress": "GPa",
        }
        for key, expected in expected_units.items():
            if units.get(key) != expected:
                issues.append({
                    "code": "unit_mismatch",
                    "field": key,
                    "expected": expected,
                    "observed": units.get(key),
                })
        return {
            "schema_version": MLIP_SCHEMA,
            "generated_at": now_iso(),
            "status": "contract_verified" if not issues else "needs_review",
            "ok": not issues,
            "issues": issues,
            "prediction": prediction if not issues else None,
            "boundary": (
                "通过字段和数值有限性检查不等于 MLIP 精度或物理一致性已验证；"
                "仍需真实模型验证能量-力一致性、适用元素和外部评测。"
            ),
        }
