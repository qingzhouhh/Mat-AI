-- Mat-AI / Materials Agent production storage schema (PostgreSQL 15+).
-- ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
-- Large curve point arrays and PDF/image binaries stay in MinIO/S3 objects;
-- this database stores control-plane state, summaries and audit references.

BEGIN;

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    workflow_id TEXT,
    operation TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued','running','succeeded','failed','cancelled','retry_scheduled')),
    resource_class TEXT NOT NULL DEFAULT 'cpu',
    priority INTEGER NOT NULL DEFAULT 100,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 1,
    input_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    checkpoint_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    result_artifact_id TEXT,
    error_code TEXT,
    error_detail TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    heartbeat_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_jobs_queue
    ON jobs(status, resource_class, priority DESC, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_user_created
    ON jobs(user_id, created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_request_id
    ON jobs(request_id);

CREATE TABLE IF NOT EXISTS job_events (
    event_id BIGSERIAL PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_job_events_job_created
    ON job_events(job_id, created_at);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    job_id TEXT REFERENCES jobs(job_id) ON DELETE SET NULL,
    artifact_type TEXT NOT NULL,
    producer TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    coordinate_space TEXT,
    units_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    confidence DOUBLE PRECISION,
    caveats_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    sha256 TEXT NOT NULL,
    byte_size BIGINT NOT NULL DEFAULT 0,
    object_key TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_artifacts_object_key
    ON artifacts(object_key);
CREATE INDEX IF NOT EXISTS idx_artifacts_user_created
    ON artifacts(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_artifacts_job
    ON artifacts(job_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_sha
    ON artifacts(sha256);

CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    job_id TEXT,
    operation TEXT,
    item_key TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'tool_result',
    display_name TEXT,
    panel_id TEXT,
    artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE SET NULL,
    result_file TEXT,
    source TEXT,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','accepted','rejected','changes_requested')),
    reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    caveat TEXT,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    decision TEXT CHECK (decision IN ('accept','reject','request_changes')),
    reviewer TEXT,
    notes TEXT,
    corrections_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_reviews_job_item
    ON reviews(COALESCE(job_id, ''), item_key);
CREATE INDEX IF NOT EXISTS idx_reviews_user_status
    ON reviews(user_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_reviews_job
    ON reviews(job_id);

CREATE TABLE IF NOT EXISTS cif_phases (
    phase_id TEXT PRIMARY KEY,
    formula TEXT NOT NULL,
    phase_name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_review'
        CHECK (status IN ('pending_review','approved','rejected')),
    available BOOLEAN NOT NULL DEFAULT false,
    source TEXT NOT NULL,
    source_id TEXT,
    source_url TEXT,
    license TEXT,
    original_filename TEXT,
    sha256 TEXT NOT NULL UNIQUE,
    object_key TEXT NOT NULL,
    uploaded_by TEXT NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    review_id TEXT REFERENCES reviews(review_id) ON DELETE SET NULL,
    reviewed_at TIMESTAMPTZ,
    reviewed_by TEXT,
    review_notes TEXT,
    space_group TEXT,
    lattice_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    density_g_cm3 DOUBLE PRECISION,
    nsites INTEGER,
    elements_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_cif_phases_formula_status
    ON cif_phases(formula, status);
CREATE INDEX IF NOT EXISTS idx_cif_phases_status
    ON cif_phases(status, uploaded_at DESC);

CREATE TABLE IF NOT EXISTS cif_review_events (
    event_id BIGSERIAL PRIMARY KEY,
    phase_id TEXT NOT NULL REFERENCES cif_phases(phase_id) ON DELETE CASCADE,
    decision TEXT NOT NULL CHECK (decision IN ('accept','reject','request_changes')),
    reviewer TEXT NOT NULL,
    notes TEXT,
    corrections_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eln_projects (
    project_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eln_samples (
    sample_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES eln_projects(project_id) ON DELETE CASCADE,
    formula TEXT,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eln_experiments (
    experiment_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES eln_projects(project_id) ON DELETE CASCADE,
    sample_id TEXT NOT NULL REFERENCES eln_samples(sample_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned'
        CHECK (status IN ('planned','running','completed','failed','cancelled')),
    recipe_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    process_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    result_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    operator TEXT,
    parent_experiment_id TEXT REFERENCES eln_experiments(experiment_id) ON DELETE SET NULL,
    idempotency_key TEXT,
    request_hash TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_eln_experiments_idempotency
    ON eln_experiments(idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_eln_experiments_sample
    ON eln_experiments(sample_id, created_at DESC);

CREATE TABLE IF NOT EXISTS eln_measurements (
    measurement_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES eln_experiments(experiment_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    data_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE SET NULL,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eln_approvals (
    approval_id BIGSERIAL PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES eln_experiments(experiment_id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    decision TEXT NOT NULL,
    approver TEXT NOT NULL,
    note TEXT,
    idempotency_key TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_eln_approvals_idempotency
    ON eln_approvals(idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS recipe_drafts (
    draft_id TEXT PRIMARY KEY,
    source_sha256 TEXT NOT NULL,
    source_filename TEXT,
    status TEXT NOT NULL DEFAULT 'draft'
        CHECK (status IN ('draft','reviewed','committed','rejected')),
    payload_json JSONB NOT NULL,
    evidence_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE SET NULL,
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_recipe_drafts_source
    ON recipe_drafts(source_sha256, created_at DESC);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id BIGSERIAL PRIMARY KEY,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT,
    target_id TEXT,
    detail_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

COMMIT;
