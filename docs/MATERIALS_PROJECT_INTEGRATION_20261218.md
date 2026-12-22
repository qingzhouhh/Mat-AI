# Materials Project Integration and Sample Audit (2026-12-18; updated 2026-12-20)

> Current status (2026-12-20): `plan_defect_study` and the vacancy/defect
> Studio entry were withdrawn. `materials-property:8107` currently exposes
> `predict_property`, `discover_materials` and `compare_materials` only
> (7 MCP servers / 41 tools). The notes below keep the earlier implementation
> record for audit history, but it is not part of the active tool surface.

## 1. What changed

The Agent previously had only a narrow Materials Project **XRD structure
adapter** inside `predict_xrd_peaks`. It could not answer general questions
such as:

- `mp-1020122` 的化学式、带隙和 e_hull 是多少？
- 找含 Li、Fe、O、带隙 1–2.5 eV、e_hull ≤ 0.05 eV/atom 的材料；
- 对比多个 `mp-id` 或化学式的性质；

Those questions fell through to local literature search or formula parsing,
which was structurally wrong: a chemical formula identifies a composition, not
a specific polymorph or database record.

Materials Project is now an **internal read-only data provider** under the
existing `materials-property` capability server. There is no independent
`materials-project` MCP service and no port `8110`:

```text
Agent deterministic router / planner
        ↓
LazyTool / MCP contract
        ↓
materials-property MCP (:8107/mcp)
   ├─ predict_property       # local trained model
   ├─ discover_materials     # profile / screening workflow
   └─ compare_materials      # multi-material matrix and tradeoffs
        ↓
agent/materials_capabilities.py
        ↓
agent/materials_project.py
        ↓
Materials Project REST v2 (/materials/summary/)
```

This keeps one capability boundary for material-property questions while
keeping the low-level API client, key, retry and cache logic separate from MCP
transport and Agent planning. Database reads are no longer exposed as
low-level tools; callers invoke research-facing actions instead.

`mp-api` is not the runtime path. It has a heavier optional dependency graph
and its import was not usable in the current environment. REST v2 avoids
making "package installed" look equivalent to "client usable" and keeps the
transport easy to audit.

## 2. Code map

| File | Responsibility |
| --- | --- |
| `agent/materials_project.py` | internal REST v2 provider: key loading, bounded retries, TTL/LRU cache and normalization |
| `agent/materials_capabilities.py` | public high-level workflows: lookup/screening and deterministic comparison |
| `agent/materials_project_route.py` | deterministic Chinese/English intent routing and concise answer formatting |
| `mcp_servers/property.py` | `materials-property` MCP registration layer exposing 3 tools on 8107 |
| `agent/xrd_phase_db.py` | explicit MP structure lookup for `predict_xrd_peaks`, reusing the internal REST provider directly |
| `agent/core.py` | routes clear MP requests before formula parsing and before any LLM call |
| `deploy/mcp_registry.json` | single source of truth for 7 MCP servers / 41 tools; assigns the 2 MP capabilities to `materials-property:8107` |
| `deploy/docker-compose.yml` | passes `MATERIALS_PROJECT_API_KEY` to servers that need the internal provider; no `mcp-materials-project` service |
| `scripts/local_stack.sh` | starts/stops 7 MCP servers and loads runtime secrets in both modes |

## 3. Capability contracts

The active Materials Project-backed public surface is two high-level tools under
`materials-property:8107`, alongside the pre-existing `predict_property` tool
(3 tools on that server in total). Both MP-backed capabilities use the common
strict `ToolResultEnvelope` and include:

- `source = materials_project_rest_v2`
- `api_version`
- `retrieved_at`
- `cache_hit`
- explicit units
- explicit `criteria`, `selection_rule` and `decision_summary`
- a `caveat` describing whether the values are DFT summaries rather than
  experimental measurements

### `discover_materials`

Lookup mode accepts `material_id` or `formula` and returns one normalized
profile plus any exact-formula polymorphs. Screening mode accepts required or
excluded elements, `chemsys`, ranges for band gap, `energy_above_hull` and
formation energy, stability, metalicity, crystal system, element count, sort
field/direction and bounded `limit`.

The response separates `mode`, compact `criteria`, `profile`, `polymorphs`,
`candidates`, `total_doc`, `returned`, `truncated` and
`decision_summary`. This prevents a single-material lookup from silently
ignoring screening filters and makes "no match" distinguishable from a
truncated result page.

Normalized material fields include:

```text
material_id, formula, chemsys, elements, nelements, nsites,
crystal_system, space_group_symbol, space_group_number,
band_gap_eV, energy_above_hull_eV_per_atom,
formation_energy_per_atom_eV, is_stable, is_metal,
density_g_cm3, volume_A3, total_magnetization_muB,
ordering, bulk_modulus_gpa, shear_modulus_gpa
```

Formula queries sort exact composition matches by `energy_above_hull`. An
`mp-id` lookup selects the exact database record without choosing a polymorph
implicitly.

### `compare_materials`

Accepts 2–10 `mp-id` or formula identifiers and selected summary fields and
returns a deterministic `matrix`, `property_columns`, `tradeoffs` and
`decision_summary`. For a formula with multiple polymorphs it selects the
lowest `energy_above_hull` entry and records that rule. Numeric tradeoffs list
minimum/maximum material IDs and spread; boolean fields list true/false groups.
It does not invent a weighted total score. When polymorph identity matters,
use explicit `mp-id` values.

The preferred field names are the normalized names returned by the provider
(`band_gap_eV`, `formation_energy_per_atom_eV`, `energy_above_hull_eV_per_atom`,
and so on). The entry point also accepts the corresponding Materials Project
source names (`band_gap`, `formation_energy_per_atom`, `energy_above_hull`,
`formula_pretty`, `density`, `volume`, `total_magnetization`, `bulk_modulus`,
`shear_modulus`) plus `symmetry`/`space_group` groups. Responses always publish
and compare the normalized names, and `property_aliases` records any remapping
so the Studio sample, direct API and MCP clients share one contract.

### Withdrawn capability

The earlier `plan_defect_study` prototype only enumerated symmetry-inequivalent
vacancy sites and returned `formation_energy_eV = null`. It did not compute
chemical potentials, charged-cell corrections, Fermi-level-dependent formation
energies, transition levels or concentrations, so it was removed from the
provider, capability layer, MCP registry, router and Studio rather than renamed
as a vacancy-study feature.

## 4. Retry, cache and failure behavior

- Timeout: default 20 seconds per HTTP request; configurable by environment.
- Retry: at most one additional attempt for timeout, network error, 429 or 5xx;
  no retry for 401/403/400/422.
- Cache: in-memory TTL/LRU, default 600 seconds and 128 entries; cache keys do
  not contain the API key.
- Errors: stable codes such as `materials_project_not_configured`,
  `materials_project_unauthorized`, `materials_project_invalid_query`,
  `materials_project_timeout` and `materials_project_temporarily_unavailable`.
- Secret safety: the key is loaded from `MATERIALS_PROJECT_API_KEY`; it is not
  written to results, logs, cache keys or exception text.

Relevant environment variables:

```text
MATERIALS_PROJECT_API_KEY
MATERIALS_PROJECT_API_URL
MATERIALS_PROJECT_TIMEOUT_SECONDS
MATERIALS_PROJECT_MAX_RETRIES
MATERIALS_PROJECT_RETRY_BACKOFF_SECONDS
MATERIALS_PROJECT_CACHE_TTL_SECONDS
```

For the local stack, put the key in `data/runtime/security.env` with mode
`600`. That file is git-ignored. `scripts/local_stack.sh` loads it in both
`local` and `api` modes. In `local` mode, authentication variables are still
cleared after loading; the read-only Materials Project key is retained.

## 5. Deterministic routing examples

The following clear requests are handled without a planner LLM call:

```text
mp-1020122 的化学式、带隙、能量高于凸包分别是多少？
找含 Li、Fe、O 且带隙在 1–2.5 eV、energy above hull < 0.05 eV/atom 的材料，列前 10 个
对比 mp-1020122 和 mp-149 的带隙、形成能和稳定性
MgS2O7 的带隙是多少
```

Unsupported wording still falls through to the bounded planner, and the two
MP capability-level tools plus `predict_property` are present in the central
registry and planner description. Vacancy/defect requests remain normal
knowledge questions and never route to Materials Project.

The repeated-call guard now stops planning after one duplicate decision and
enters answer formatting from existing evidence. It no longer emits the same
tool decision repeatedly until `max_iterations`.

## 6. Audit of the pasted sample outputs

### Rietveld chart output

Verdict: **mostly reasonable with important boundaries**.

- OCR role binding for `Sim`, `Exp` and `Difference`, x-axis calibration,
  Bragg tick detection and per-role peak lists are credible for a rendered
  Rietveld-style figure.
- `normalized RMS = 0.105` was computed in the pixel domain. It is a visual
  difference metric, **not** crystallographic `Rwp`, `Rp`, `GOF` or a fitting
  residual from the original refinement output.
- Converted d-spacings depend on the assumed Cu Kα wavelength. They are useful
  approximations for ticks, not phase identification by themselves.
- Positions in the difference trace are residual-location candidates. They
  should not all be reported as crystal Bragg reflections.

### Person/entity questions

Verdict: **the old outputs were not acceptable, and the routing bug was fixed**.

- `介绍一下张微光` previously fell into local semantic retrieval and produced
  an evidence-missing answer. The extractor now recognizes `介绍一下 + 中文姓名`
  as a person mention and routes it to the safe general-knowledge path rather
  than unrelated local chunks.
- `介绍一下刘建军，中科院硅酸盐所的` previously risked returning another
  researcher (for example 刘永福). Exact institution-qualified aliases were
  added for the Shanghai Institute of Ceramics, CAS group. The result now uses
  the exact prior and retains the same-name caveat. A bare `刘建军` is still not
  forced to one institution.
- General principle: a semantic neighbour or a same-surname author in a PDF is
  not evidence about the queried person.

### Materials Project questions

Verdict: **the old answers were not reasonable because the capability did not
exist**. Queries such as `mp-1020122`, property screening and multi-property
comparison are now handled by the capability-level tools described above.

### Chemistry and spectroscopy QA

Verdict: **partly correct, but several answers need scientific tightening**.

- `MgS2O7` is magnesium pyrosulfate/disulfate, not magnesium sulfate. In
  `S2O7^2-`, sulfur is in an oxoanion with high formal oxidation state; it is
  incorrect to explain it simply as `S2-` by analogy with sulfide.
- `TaS2` has Ta as the cation and S as the anion in the usual layered
  dichalcogenide description. The prior output saying `TaN` was a typo and
  should be rejected.
- XPS peak height is not directly elemental concentration; quantification needs
  sensitivity factors, baseline/background handling and usually peak fitting.
- EIS semicircle diameter often approximates `Rct`, and low-frequency slope is
  often diffusion-like, but the interpretation depends on the equivalent
  circuit and electrode geometry.
- General chemistry explanations without a matched local source must be marked
  as model knowledge and should not pretend to be verified database output.

## 7. Open-source model scope

Currently integrated and verified:

- `pymatgen` structure parsing and phase/property calculations;
- `pymatgen-analysis-defects` vacancy candidate generation;
- Materials Project REST v2 as an explicit online data source.

Not silently enabled:

- MLIPs such as CHGNet/MatGL/MACE/Orb;
- substitution/interstitial defect formation-energy models;
- unvalidated defect checkpoints.

Those should be separate model services with checkpoint hash, license, training
data and uncertainty metadata. The current vacancy generator output is a clean
input boundary for such a model; until one is validated, formation energy stays
null rather than being guessed.

## 8. Verification commands

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

# Direct in-process CLI calls need the runtime key exported.
set -a
source data/runtime/security.env
set +a

$PY -m pytest -q \
  agent/tests/test_materials_project_integration.py \
  agent/tests/test_xrd_prediction.py \
  agent/tests/test_tool_contracts.py

./scripts/local_stack.sh restart local
./scripts/local_stack.sh check-http
curl -fsS http://127.0.0.1:8090/ready
```

The runtime is ready only when `/ready` reports 7 MCP servers; port `8110` is
not used, and `materials-property:8107` exposes `predict_property`,
`discover_materials` and `compare_materials`.

## 9. 2026-12-19 hardening

- Added a deterministic admission guard for `plan_defect_study`; plain
  cation/anion or vacancy-formation-energy concept questions stay on the local
  knowledge path.
- Fixed duplicate planner calls: one `skip` record is followed immediately by
  answer formatting instead of repeated identical decisions.
- Added explicit Qwen general-knowledge provenance when no tool evidence was
  returned.
- Added and indexed authoritative local notes for `MgS₂O₇` formal oxidation
  states, `TaS₂` vacancy labels, XPS quantification, EIS interpretation,
  vacancy formation energy and GATGNN scope. The rebuilt BM25 index contains
  `14878` chunks.
- Real API smoke verified `mp-1020122 = MgS2O7`, band gap `5.5211 eV`,
  e_hull `0 eV/atom`; Li/Fe/O screening returned `413` matches; vacancy
  enumeration returned `11` symmetry-inequivalent candidates with formation
  energy kept `null`.
- HTTP MCP smoke passed for `discover_materials`, `compare_materials` and
  `plan_defect_study`; `compare_materials` returned a 2/2 deterministic matrix
  and `plan_defect_study` kept formation energy `null`.
- Full regression: `537 passed, 21 subtests passed`; all 7 MCP endpoints and
  `/ready` are healthy, and port `8110` is closed.

## 10. 2026-12-19：`mp-id` 概念题与空查询边界

- `mp-id`/`mp-ids` 是 Materials Project 的编号字段概念，不是真实材料 ID；
  真实编号格式为 `mp-` 加数字（如 `mp-149`）。
- `discover_materials` 现在拒绝空查询、纯概念词和无效 `material_id`，返回
  `materials_project_query_required`，不再把概念词当作材料 ID 查询后回答
  “未找到条目”。
- Agent 规划器在调用 `discover_materials` / `compare_materials` 前再次检查：
  若问题是 mp-id 概念/格式解释，直接走普通知识回答，不触发数据库工具。
- 新增回归：
  `test_discover_materials_rejects_concept_word_and_empty_query`、
  `test_mp_id_concept_question_cannot_call_database_tool`。

