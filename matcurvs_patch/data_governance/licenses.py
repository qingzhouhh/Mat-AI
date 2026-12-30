"""Queryable license and redistribution status for supported data sources."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from matcurvs_patch.data_governance.contracts import LICENSE_REGISTRY_SCHEMA


LICENSE_REGISTRY: dict[str, dict[str, Any]] = {
    "matcurvs_l1": {
        "license_status": "access_controlled",
        "redistribution": "review_required",
        "official_url": "https://huggingface.co/datasets/yinliang22/matcurvs",
        "notes": "Confirm upstream access and redistribution terms before publishing data.",
    },
    "matcurvs_l2": {
        "license_status": "access_controlled",
        "redistribution": "review_required",
        "official_url": "https://huggingface.co/datasets/yinliang22/matcurvs",
        "notes": "Confirm upstream access and redistribution terms before publishing data.",
    },
    "project_synthetic": {
        "license_status": "project_generated",
        "redistribution": "allowed_with_project_notice",
        "official_url": None,
        "notes": "Generated locally by deterministic project code; no external image assets.",
    },
    "digitizerbench": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://github.com/MaterialEyes/DigitizerBench",
        "notes": "Verify repository, annotation license, and image rights before ingestion.",
    },
    "line": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Confirm the official LineEX project and license during ingestion.",
    },
    "linex": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Confirm the official LineEX project and license during ingestion.",
    },
    "plotqa": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://github.com/aburnap/PlotQA",
        "notes": "Verify image and annotation licenses; not a pixel-trajectory substitute.",
    },
    "starrydata2": {
        "license_status": "public_open",
        "redistribution": "allowed_with_conditions",
        "official_url": "https://github.com/starrydata/starrydata_datasets",
        "notes": "Official CSV datasets are CC BY 4.0 with attribution; raw paper images and standalone manual annotations do not inherit this status.",
    },
    "materials_project": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://materialsproject.org/",
        "notes": "Verify API terms, fields, and redistribution conditions.",
    },
    "bandgap": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Verify the original dataset source, version, field semantics and redistribution terms.",
    },
    "formation_energy": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Verify the original calculation source and whether the local snapshot may be redistributed.",
    },
    "materialsqa": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Literature-derived QA content requires source-level attribution and license review.",
    },
    "chinese_materials": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Verify collection provenance and redistribution terms before external use.",
    },
    "science_materials": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Verify the source snapshot, columns, units and redistribution terms before external use.",
    },
    "cod": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://www.crystallography.net/cod/",
        "notes": "Audit the local COD snapshot version and attribution terms before redistribution.",
    },
    "sciglass": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": None,
        "notes": "Confirm official access, experimental metadata and redistribution terms.",
    },
    "rruff": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://rruff.info/",
        "notes": "Confirm spectrum-specific attribution and redistribution terms.",
    },
    "nist_xps": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://srdata.nist.gov/xps/",
        "notes": "Reference peak tables are not raw spectra; retain context and citation.",
    },
    "openalex": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://openalex.org/",
        "notes": "Record snapshot date, attribution and per-field license status.",
    },
    "matscholar": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://api.matscholar.com/",
        "notes": "API use and derived-text redistribution require separate review.",
    },
    "matbench": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://matbench.materialsproject.org/",
        "notes": "Benchmark data must remain separate from training and locked Holdout.",
    },
    "jarvis": {
        "license_status": "public_open",
        "redistribution": "allowed_with_conditions",
        "official_url": "https://github.com/usnistgov/jarvis",
        "notes": "JARVIS-DFT 3D dft_3d is CC BY 4.0 with attribution; STM images, raw calculation archives and other JARVIS datasets require separate review.",
    },
    "nomad": {
        "license_status": "review_required",
        "redistribution": "review_required",
        "official_url": "https://nomad-lab.eu/",
        "notes": "Verify download conditions and redistribution terms.",
    },
}


def get_license_record(source: str) -> dict[str, Any]:
    key = str(source or "").strip().lower()
    if key not in LICENSE_REGISTRY:
        return {
            "source": key or "unknown",
            "license_status": "unknown",
            "redistribution": "verification_required",
            "official_url": None,
            "notes": "Source is not present in the local license registry.",
        }
    return {"source": key, **deepcopy(LICENSE_REGISTRY[key])}


def license_registry_snapshot() -> dict[str, Any]:
    return {
        "schema_version": LICENSE_REGISTRY_SCHEMA,
        "sources": {
            source: get_license_record(source)
            for source in sorted(LICENSE_REGISTRY)
        },
    }
