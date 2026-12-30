"""Traceable dataset ingestion, splitting, validation, and synthetic generation."""

from matcurvs_patch.data_governance.annotations import normalize_annotation
from matcurvs_patch.data_governance.contracts import (
    ANNOTATION_SCHEMA,
    DATA_GOVERNANCE_SCHEMA,
    DUPLICATE_REPORT_SCHEMA,
    HOLDOUT_LOCK_SCHEMA,
    LABEL_MANIFEST_SCHEMA,
    SAMPLE_MANIFEST_SCHEMA,
    SPLIT_MANIFEST_SCHEMA,
    SYNTHETIC_DATASET_SCHEMA,
    VALIDATION_REPORT_SCHEMA,
)
from matcurvs_patch.data_governance.images import (
    detect_duplicate_groups,
    inspect_image,
)
from matcurvs_patch.data_governance.external_source_review import (
    build_stage9_2_1_reports,
    merge_external_source_reviews_into_registry,
    validate_external_source_reviews,
    verify_protected_baselines,
)
from matcurvs_patch.data_governance.external_staging import (
    build_registry_snapshot,
    build_stage9_2_2_acceptance,
    extract_starrydata2_battery_subset,
    run_stage9_2_2,
    scan_raw_asset_catalog,
    verify_staged_files,
)
from matcurvs_patch.data_governance.licenses import (
    get_license_record,
    license_registry_snapshot,
)
from matcurvs_patch.data_governance.manifest import build_governance_dataset
from matcurvs_patch.data_governance.splitting import (
    build_holdout_lock,
    build_split_manifest,
    plan_group_splits,
    validate_group_isolation,
)
from matcurvs_patch.data_governance.synthetic import (
    generate_synthetic_dataset,
    plan_synthetic_dataset,
)
from matcurvs_patch.data_governance.validation import validate_governance_dataset

__all__ = [
    "ANNOTATION_SCHEMA",
    "DATA_GOVERNANCE_SCHEMA",
    "DUPLICATE_REPORT_SCHEMA",
    "HOLDOUT_LOCK_SCHEMA",
    "LABEL_MANIFEST_SCHEMA",
    "SAMPLE_MANIFEST_SCHEMA",
    "SPLIT_MANIFEST_SCHEMA",
    "SYNTHETIC_DATASET_SCHEMA",
    "VALIDATION_REPORT_SCHEMA",
    "build_governance_dataset",
    "build_holdout_lock",
    "build_registry_snapshot",
    "build_split_manifest",
    "build_stage9_2_1_reports",
    "build_stage9_2_2_acceptance",
    "detect_duplicate_groups",
    "generate_synthetic_dataset",
    "get_license_record",
    "inspect_image",
    "extract_starrydata2_battery_subset",
    "license_registry_snapshot",
    "merge_external_source_reviews_into_registry",
    "normalize_annotation",
    "plan_group_splits",
    "plan_synthetic_dataset",
    "run_stage9_2_2",
    "scan_raw_asset_catalog",
    "validate_governance_dataset",
    "validate_external_source_reviews",
    "validate_group_isolation",
    "verify_protected_baselines",
    "verify_staged_files",
]
