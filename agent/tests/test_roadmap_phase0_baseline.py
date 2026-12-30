from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PHASE0 = ROOT / "docs/roadmap/phase0"

DELIVERABLES = (
    "MAT_AI_BASELINE_REPORT.md",
    "MAT_AI_ARCHITECTURE.md",
    "MAT_AI_CAPABILITY_MATRIX.json",
    "MAT_AI_MODEL_REGISTRY_AUDIT.json",
    "MAT_AI_DATA_SOURCE_MATRIX.json",
    "MAT_AI_TECH_DEBT.md",
    "MAT_AI_ROADMAP_1.0.md",
    "MAT_AI_ROADMAP_ACCEPTANCE.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(name: str) -> dict[str, object]:
    payload = json.loads((PHASE0 / name).read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def test_phase0_package_contains_all_deliverables_and_valid_hashes() -> None:
    for name in DELIVERABLES:
        assert (PHASE0 / name).is_file(), name

    checksum_lines = (PHASE0 / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    recorded = {}
    for line in checksum_lines:
        digest, name = line.split("  ", 1)
        recorded[name] = digest
    assert set(recorded) == set(DELIVERABLES)
    for name, digest in recorded.items():
        assert digest == _sha256(PHASE0 / name)

    acceptance = _load("MAT_AI_ROADMAP_ACCEPTANCE.json")
    assert acceptance["phase0_complete"] is True
    assert acceptance["roadmap_complete"] is False
    assert acceptance["required_deliverable_count"] == 8

    for source_ref in acceptance["source_refs"]:
        path = ROOT / source_ref["path"]
        assert path.is_file()
        assert source_ref["sha256"] == _sha256(path)


def test_phase0_acceptance_keeps_scientific_live_and_release_gates_closed() -> None:
    acceptance = _load("MAT_AI_ROADMAP_ACCEPTANCE.json")
    assert acceptance["architecture_alignment"] == "substantially_aligned"
    assert acceptance["overall_project_state"] == "local_demo_ready_with_restrictions"
    assert acceptance["decision"]["full_roadmap_acceptance_satisfied"] is False
    assert acceptance["decision"]["release_ready"] is False
    assert acceptance["decision"]["scientifically_verified"] is False
    assert acceptance["decision"]["wp11_release_candidate_allowed"] is False

    gates = acceptance["critical_gates"]
    assert gates["demo_ready"] is True
    assert gates["demo_ready_with_restrictions"] is True
    assert gates["live_service_verified"] is False
    assert gates["scientifically_verified"] is False
    assert gates["g7_ready"] is False
    assert gates["offline_candidate_accepted"] is False
    assert gates["production_promotion_allowed"] is False
    assert gates["bandgap_training_authorized"] is False
    assert gates["g9_candidate_acceptance_passed"] is False
    assert gates["wp11_release_candidate_allowed"] is False
    assert gates["release_ready"] is False

    safety = acceptance["safety_boundaries"]
    assert all(value is False for value in safety.values())


def test_capability_matrix_uses_real_paths_and_separates_status_layers() -> None:
    matrix = _load("MAT_AI_CAPABILITY_MATRIX.json")
    assert matrix["inventory"]["mcp_server_count"] == 7
    assert matrix["inventory"]["mcp_tool_count"] == 44

    capabilities = matrix["capabilities"]
    assert isinstance(capabilities, list)
    assert len(capabilities) == 19
    ids = [item["capability_id"] for item in capabilities]
    assert len(ids) == len(set(ids))
    assert matrix["summary"]["capability_count"] == len(capabilities)
    assert matrix["summary"]["missing_code_paths"] == 0

    for item in capabilities:
        assert item["code_paths"]
        assert all((ROOT / path).exists() for path in item["code_paths"])
        assert item["live_service_state"] != "verified"
        assert item["scientific_state"] != "verified"
        assert item["release_state"] != "approved"


def test_model_audit_matches_manifest_and_preserves_admission_blocks() -> None:
    manifest = json.loads((ROOT / "deploy/model_assets.manifest.json").read_text(encoding="utf-8"))
    audit = _load("MAT_AI_MODEL_REGISTRY_AUDIT.json")

    expected_ids = [item["id"] for item in manifest["assets"]]
    actual_ids = [item["asset_id"] for item in audit["registered_assets"]]
    assert actual_ids == expected_ids
    assert audit["registered_asset_count"] == len(expected_ids) == 13
    assert audit["manifest_relative_path_present_count"] == 11
    assert audit["rag_binding_verified_count"] == 2
    assert audit["unregistered_observed_asset_count"] == 1

    for item in audit["registered_assets"]:
        assert item["scientifically_verified"] is False
        assert item["candidate_accepted"] is False
        assert item["production_approved"] is False

    mlip = audit["unregistered_observed_assets"][0]
    assert mlip["manifest_registered"] is False
    assert mlip["scientifically_verified"] is False
    assert mlip["production_approved"] is False

    state = audit["global_admission_state"]
    assert state["g7_ready"] is False
    assert state["g9_candidate_acceptance_passed"] is False
    assert state["wp11_release_candidate_allowed"] is False
    assert state["release_ready"] is False


def test_data_matrix_is_fail_closed_for_subresources_and_production() -> None:
    matrix = _load("MAT_AI_DATA_SOURCE_MATRIX.json")
    assert matrix["summary"]["source_count"] == len(matrix["sources"]) == 7
    assert matrix["summary"]["approved_internal_production_source_count"] == 0
    assert matrix["summary"]["external_exposure_allowed_count"] == 0
    assert matrix["summary"]["all_permissions_fail_closed"] is True

    by_id = {item["source_id"]: item for item in matrix["sources"]}
    assert {"materials_project", "jarvis", "starrydata2"}.issubset(by_id)
    for item in matrix["sources"]:
        assert item["fail_closed"] is True
        assert item["production_access_allowed"] is False

    jarvis_components = {item["component"] for item in by_id["jarvis"]["components"]}
    assert {"jarvis_stm_images", "jarvis_raw_calculation_archives", "jarvis_d3_and_cfid"} <= jarvis_components
    starry_components = {item["component"] for item in by_id["starrydata2"]["components"]}
    assert {"original_paper_images", "independent_human_annotations", "derived_paper_image_data"} <= starry_components

    text = " ".join(matrix["prohibited_inferences"])
    assert "Starrydata2" in text
    assert "human image-level truth" in text
    assert "JARVIS-DFT-3D" in text


def test_phase0_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase0_baseline.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE0_CHECK=passed" in result.stdout
