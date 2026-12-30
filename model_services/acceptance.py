"""Stage 12 acceptance for independent material AI service contracts."""
from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_services.active_learning import rank_review_queue
from model_services.bandgap import BandGapService, audit_bandgap_data
from model_services.mlip import MLIPService
from model_services.structure import CrystalStructureService


STAGE12_SCHEMA = "mat-ai/stage12-acceptance/v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _service_contracts() -> dict[str, Any]:
    return {
        "schema_version": "mat-ai/material-ai-service-contracts/v1",
        "generated_at": _now(),
        "services": {
            "bandgap": {
                "entrypoint": "model_services.BandGapService.predict",
                "input": {"formula": "chemical formula string"},
                "output": [
                    "prediction", "unit", "model_version", "input_hash",
                    "uncertainty_or_null", "limitations", "source",
                ],
                "reuse": "mcp_servers.property.predict_property",
                "status": "runtime_verified_without_calibrated_uncertainty",
            },
            "crystal_structure": {
                "entrypoint": "model_services.CrystalStructureService",
                "input": ["CIF", "POSCAR", "structure text"],
                "output": [
                    "formula", "elements", "lattice", "sites", "periodic_pbc",
                    "symmetry", "neighbor_graph", "validation", "input_hash",
                ],
                "engine": "pymatgen",
                "boundary": "deterministic parsing, not a learned generator",
            },
            "mlip": {
                "entrypoint": "model_services.MLIPService",
                "required_outputs": {
                    "energy": "eV",
                    "forces": "n_atoms x 3, eV/A",
                    "stress": "3 x 3, GPa",
                },
                "required_checks": [
                    "finite_values", "periodic_consistency",
                    "energy_force_sign_and_units", "species_domain_coverage",
                    "out_of_domain_detection",
                ],
                "truth_relation": "F_i = -dE/dr_i",
                "availability": "requires_live_model",
            },
            "active_learning": {
                "entrypoint": "model_services.rank_review_queue",
                "input": ["uncertainty", "ood_score"],
                "output": ["priority_score", "review_queue", "uncalibrated_flag"],
                "training_ingestion_allowed": False,
                "human_review_required": True,
            },
        },
    }


def run_stage12_acceptance(
    root: str | Path,
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bandgap_data = audit_bandgap_data(root)
    bandgap_runtime = BandGapService(root / "models").predict("SiO2")

    structure_service = CrystalStructureService()
    structure_probe = structure_service.analyze_file(
        root / "data/structures/cif/si_diamond.cif",
        neighbor_cutoff_A=3.0,
    )

    mlip = MLIPService(root)
    mlip_availability = mlip.availability()
    mlip_evaluation = mlip.evaluate({
        "structure": {"formula": "Si"},
        "energy": True,
        "forces": True,
        "stress": True,
    })

    active_learning = rank_review_queue(
        [
            {
                "candidate_id": "contract_fixture_a",
                "uncertainty": 0.80,
                "ood_score": 0.40,
                "source": "stage12_contract_fixture",
                "license_status": "not_applicable_fixture",
            },
            {
                "candidate_id": "contract_fixture_b",
                "uncertainty": 0.35,
                "ood_score": 0.90,
                "source": "stage12_contract_fixture",
                "license_status": "not_applicable_fixture",
            },
        ]
    )
    active_learning["fixture_only"] = True
    active_learning["production_candidates_ingested"] = False

    requirements = [
        {
            "id": "bandgap_data_audit",
            "status": bandgap_data.get("status"),
            "detail": (
                f"train {bandgap_data.get('train', {}).get('expanded_count', 0)}，"
                f"test {bandgap_data.get('test', {}).get('expanded_count', 0)}；"
                f"license={bandgap_data.get('license_status')}"
            ),
        },
        {
            "id": "bandgap_runtime_service",
            "status": bandgap_runtime.get("status"),
            "detail": (
                f"SiO2 prediction={bandgap_runtime.get('prediction')} "
                f"{bandgap_runtime.get('unit')}; uncertainty="
                f"{bandgap_runtime.get('uncertainty_status')}"
            ),
        },
        {
            "id": "crystal_structure_runtime_service",
            "status": structure_probe.get("status"),
            "detail": (
                f"{structure_probe.get('structure', {}).get('formula')}; "
                f"atoms={structure_probe.get('structure', {}).get('atom_count')}; "
                "CIF/POSCAR parser + lattice/symmetry/neighbor graph"
            ),
        },
        {
            "id": "mlip_service_boundary",
            "status": mlip_availability.get("status"),
            "detail": mlip_availability.get("message"),
        },
        {
            "id": "active_learning_review_queue",
            "status": active_learning.get("status"),
            "detail": (
                "契约夹具验证排序与人工复核边界；"
                "未写入训练集，未使用真实候选数据"
            ),
        },
    ]
    statuses = [str(item.get("status")) for item in requirements]
    if "failed" in statuses or "unavailable" in statuses:
        overall = "failed"
    elif "needs_review" in statuses:
        overall = "needs_review"
    elif "requires_live_model" in statuses:
        overall = "requires_live_model"
    elif "requires_live_dataset" in statuses:
        overall = "requires_live_dataset"
    elif all(status == "contract_verified" for status in statuses):
        overall = "contract_verified"
    else:
        overall = "verified"
    ok = overall not in {"failed", "needs_review"}

    contracts = _service_contracts()
    outputs = {
        "bandgap_data_audit": _write_json(
            output_dir / "bandgap_data_audit.json",
            bandgap_data,
        ),
        "bandgap_runtime_probe": _write_json(
            output_dir / "bandgap_runtime_probe.json",
            bandgap_runtime,
        ),
        "structure_runtime_probe": _write_json(
            output_dir / "structure_runtime_probe.json",
            structure_probe,
        ),
        "mlip_availability": _write_json(
            output_dir / "mlip_availability.json",
            mlip_evaluation,
        ),
        "active_learning_contract": _write_json(
            output_dir / "active_learning_contract.json",
            active_learning,
        ),
        "service_contracts": _write_json(
            output_dir / "service_contracts.json",
            contracts,
        ),
    }
    report = {
        "schema_version": STAGE12_SCHEMA,
        "generated_at": _now(),
        "project_root": str(root),
        "status": overall,
        "ok": ok,
        "release_ready": overall == "verified",
        "scope": "independent_material_ai_service_boundaries",
        "requirements": requirements,
        "production_weights_modified": False,
        "training_or_holdout_modified": False,
        "written_files": {
            **outputs,
            "stage12_acceptance": str(output_dir / "stage12_acceptance.json"),
        },
        "boundary": (
            "带隙与晶体结构服务已做真实本地运行探针；"
            "MLIP 当前只提供服务契约，真实运行条件未满足时明确为 requires_live_model；"
            "主动学习仅验证排序契约，不把夹具或未校准分数当作训练数据。"
        ),
    }
    _write_json(output_dir / "stage12_acceptance.json", report)
    return report
