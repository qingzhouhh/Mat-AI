# Cache Policies and Cold Evaluation

## Normal runtime

Normal Agent requests keep content-addressed caches:

- VLM curve count by image SHA-256;
- semantic OCR by image SHA and pipeline fingerprint;
- trajectory by image SHA, curve count and pipeline fingerprint;
- axis calibration by image SHA and calibration version.

These caches are user-visible performance features and should remain enabled in
normal operation. A repeated upload may receive a new filename while retaining
the same content hash, so count or trajectory reuse is expected.

## Strict cold evaluation

Set a fresh cache namespace before starting or calling the MatCurvs handler:

```bash
MATCURVS_CACHE_ROOT="$(mktemp -d)" \
  /root/autodl-tmp/local-llama/venv/bin/python your_evaluation.py
```

The namespace isolates:

- semantic OCR cache;
- trajectory cache;
- calibration cache;
- runtime-generated curve-count cache.

When the namespace is not the normal project root, the prebuilt global count
CSV is intentionally ignored. The VLM must derive K for that cold request.

The distinction is:

```text
cold: first time this image + current pipeline fingerprint
warm: previous identical image + pipeline/config reuse
```

During cold evaluation, `semantic_cache_hit=true` can still appear inside one
`extract_curves` call: semantic preflight writes the fresh isolated namespace,
and a later stage reads that request's own result back. This is request-local
reuse, not a historical warm-cache hit.

`scripts/evaluate_agent_hybrid_hold90.py` therefore records:

```text
preexisting_cache_file_count          # files present before the call; must be 0
trajectory_cache_hit                  # old trajectory cache reuse; must be false
semantic_cache_hit_scope              # within_request when present
request_local_semantic_reuses         # counted separately in the summary
cold_cache_namespace_verified         # isolated namespace actually received cache files
```

`cold_cache_verified=true` requires zero trajectory hits, zero preexisting-cache
panels and every evaluated panel's isolated namespace to be verified. An oracle-K
run never shares a namespace with the automatic-K run for the same panel.

Model residency is not an output cache. Persistent OCR/Plottracer processes may
stay warm during cold evaluation because model loading has already moved to
service startup.
