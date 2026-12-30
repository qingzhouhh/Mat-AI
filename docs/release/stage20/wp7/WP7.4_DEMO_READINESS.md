# WP7.4 演示就绪报告

四个演示直接复用现有 Agent 框架、MCP 工具、Stage 18 真实链路和本地样例，不另建 Demo Agent。

- 结论：`demo_ready_with_restrictions`
- 就绪演示：4/4
- 所有演示均保留降级、复核和授权边界。

## 1. 论文到实验曲线

- ID：`demo_a_paper_to_curve`
- 状态：`ready_with_restrictions`
- 就绪：是

执行步骤：

- 提取真实论文正文、图片、Figure、Caption 和 Panel。
- 对选中的真实 Panel 做图型分类、曲线计数和 MatCurvs 多曲线提取。
- 生成曲线数据、overlay 和可下载产物，并保留工具降级原因。

实际结果：

```json
{
  "captions": 7,
  "coordinate_space": "real",
  "curve_chain_artifacts": 6,
  "curve_chain_status": "degraded_behavior",
  "curve_count": 2,
  "curve_trace_id": "trace_stage18_e2e_5_63fdd0f44a",
  "figures": 7,
  "line_panels": 12,
  "pages": 13,
  "panels": 12,
  "paper_chain_artifacts": 30,
  "paper_chain_status": "degraded_behavior",
  "paper_trace_id": "trace_stage18_e2e_1_553e47b25b"
}
```

边界：

- 论文配方提取为降级结果，需要人工复核。
- MatCurvs 已提取两条曲线且坐标空间为 real，但存在 legend_binding_unconfirmed。
- 本地论文仅用于内部复核，不能再分发。

证据：`data/reports/wp7/stage18/stage18_acceptance.json`、`data/reports/wp7/stage18/stage18_e2e_matrix.json`、`data/reports/wp7/stage18/stage18_trace_audit.json`、`data/reports/wp7/stage18/stage18_job_recovery_audit.json`、`data/reports/wp7/stage18/stage18_review_revision_audit.json`

## 2. 材料性质查询与证据比较

- ID：`demo_b_materials_evidence`
- 状态：`ready_with_restrictions`
- 就绪：是

执行步骤：

- 在 local_audit 模式解析材料实体并查询 MP、JARVIS 和 Starrydata2。
- 保留数据源、版本、单位、记录数和 Registry 状态。
- 切换 production 模式验证访问门禁保持 fail-closed。

实际结果：

```json
{
  "access_mode": "local_audit",
  "jarvis": {
    "record_count": 3,
    "records": [
      {
        "dataset_id": "jarvis",
        "formula": "TiO2",
        "material_id": "JVASP-10036",
        "property": null,
        "registry_status": "raw_audit_verified_not_staged",
        "source": "jarvis",
        "source_version": "jarvis-tools release v2024.10.30 (commit ac16eb5e6b5eb89360bcada5b1356e8144510422, published 2024-11-20); JARVIS-DFT 3D data file jdft_3d-12-12-2022.json via Figshare DOI 10.6084/m9.figshare.6815699; official database table lists 75,993 entries.",
        "unit": null,
        "value": null
      },
      {
        "dataset_id": "jarvis",
        "formula": "TiO2",
        "material_id": "JVASP-104",
        "property": null,
        "registry_status": "raw_audit_verified_not_staged",
        "source": "jarvis",
        "source_version": "jarvis-tools release v2024.10.30 (commit ac16eb5e6b5eb89360bcada5b1356e8144510422, published 2024-11-20); JARVIS-DFT 3D data file jdft_3d-12-12-2022.json via Figshare DOI 10.6084/m9.figshare.6815699; official database table lists 75,993 entries.",
        "unit": null,
        "value": null
      },
      {
        "dataset_id": "jarvis",
        "formula": "TiO2",
        "material_id": "JVASP-10490",
        "property": null,
        "registry_status": "raw_audit_verified_not_staged",
        "source": "jarvis",
        "source_version": "jarvis-tools release v2024.10.30 (commit ac16eb5e6b5eb89360bcada5b1356e8144510422, published 2024-11-20); JARVIS-DFT 3D data file jdft_3d-12-12-2022.json via Figshare DOI 10.6084/m9.figshare.6815699; official database table lists 75,993 entries.",
        "unit": null,
        "value": null
      }
    ],
    "status": "ok",
    "warnings": [
      "jarvis:local_audit_only",
      "jarvis:service_exposure_not_authorized"
    ]
  },
  "materials_project": {
    "record_count": 8,
    "records": [
      {
        "dataset_id": "materials_project",
        "formula": "Si",
        "material_id": "mp-aaaaaabb",
        "property": "band_gap",
        "registry_status": "raw_audited_license_pending",
        "source": "materials_project",
        "source_version": "2026.09.28",
        "unit": "eV",
        "value": 0.0
      },
      {
        "dataset_id": "materials_project",
        "formula": "Si",
        "material_id": "mp-aaaaaabb",
        "property": "density",
        "registry_status": "raw_audited_license_pending",
        "source": "materials_project",
        "source_version": "2026.09.28",
        "unit": "g/cm^3",
        "value": 3.34221774158967
      },
      {
        "dataset_id": "materials_project",
        "formula": "Si",
        "material_id": "mp-aaaaaabi",
        "property": "band_gap",
        "registry_status": "raw_audited_license_pending",
        "source": "materials_project",
        "source_version": "2026.09.28",
        "unit": "eV",
        "value": 0.0
      },
      {
        "dataset_id": "materials_project",
        "formula": "Si",
        "material_id": "mp-aaaaaabi",
        "property": "density",
        "registry_status": "raw_audited_license_pending",
        "source": "materials_project",
        "source_version": "2026.09.28",
        "unit": "g/cm^3",
        "value": 3.1795272081292705
      }
    ],
    "status": "ok",
    "warnings": [
      "materials_project:formula_resolved_to_multiple_source_candidates",
      "materials_project:multiple_polymorphs_or_candidates_require_review",
      "materials_project:formula_resolution_is_source_scoped_not_global_identity",
      "materials_project:formula_candidate_result_limit_reached",
      "materials_project:local_audit_only",
      "materials_project:service_exposure_not_authorized",
      "materials_project:license_review_required"
    ]
  },
  "production_fail_closed": true,
  "resolution": {
    "canonical_formula": "Si",
    "phase_candidate_count": 1,
    "resolution": "local_exact_candidate",
    "status": "ok"
  },
  "starrydata2": {
    "record_count": 1,
    "records": [
      {
        "dataset_id": "starrydata2",
        "formula": null,
        "material_id": "43257:47124",
        "property": "Discharge capacity",
        "registry_status": "staged_isolated_subset",
        "source": "starrydata2",
        "source_version": "GitHub dated release data-20261224 (published 2026-12-24; tag commit 0d8edce2e459727c90976cf55c589623fcdf36e7); manifest db_snapshot 2026-12-25 02:00:02 UTC+0900; Figshare monthly snapshot 20261201_starrydata2 DOI 10.6084/m9.figshare.35162644.v1.",
        "unit": "A*s/kg",
        "value": null
      }
    ],
    "status": "ok",
    "warnings": [
      "starrydata2:experimental_curve_result_truncated",
      "starrydata2:local_audit_only",
      "starrydata2:service_exposure_not_authorized"
    ]
  }
}
```

边界：

- 结果来自本地归档的 local_audit 查询，不代表生产 API 已开放。
- 不同来源的结构、方法、版本和单位不可静默合并；缺失或未授权信息保持显式标记。
- Starrydata2 数值曲线不能替代图像级人工真值。

证据：`configs/data_governance/external_sources.v1.json`、`docs/release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md`

## 3. 电化学曲线分析

- ID：`demo_c_electrochem_analysis`
- 状态：`ready_with_restrictions`
- 就绪：是

执行步骤：

- 把 Nyquist 几何点提交给 EIS 指标分析，并保留无频率轴的边界。
- 把带显式电流、质量、时间和电压单位的 GCD 点提交给容量/能量积分。
- 用同一 GCD 曲线去掉必要参数，确认返回 needs_review 而不是猜测结果。

实际结果：

```json
{
  "eis": {
    "assumptions": [
      "没有频率轴时只能从 Nyquist 几何交点近似 Rs/Rct，不能验证等效电路"
    ],
    "metrics": [
      {
        "confidence": 0.55,
        "method": "nyquist_geometric_real_axis_crossing",
        "name": "Rs",
        "unit": "ohm",
        "value": 7.5
      },
      {
        "confidence": 0.5,
        "method": "maximum_absolute_imaginary_component_proxy",
        "name": "nyquist_x_at_max_abs_y",
        "unit": "ohm",
        "value": 40.0
      },
      {
        "confidence": 0.5,
        "method": "two_real_axis_crossings",
        "name": "Rct_geometric_estimate",
        "unit": "ohm",
        "value": 57.5
      }
    ],
    "nyquist_geometry_only": true,
    "real_axis_crossings": [
      7.5,
      65.0
    ],
    "status": "ok",
    "warnings": [
      "Rct 不是等效电路拟合值；需要频率轴、模型、参数边界和 RMSE/chi-square 才能正式拟合"
    ]
  },
  "gcd": {
    "assumptions": [
      "比容量按所选时间区间的总电荷 IΔt/(3.6m) 计算；未区分充电/放电支路"
    ],
    "duration_s": 3600.0,
    "energy_density_Wh_kg": 3500.0,
    "specific_capacity_mAh_g": 1000.0,
    "status": "ok",
    "warnings": [
      "全曲线积分不等于可逆比容量；需要分别选择放电支路或截止电压区间"
    ]
  },
  "missing_inputs": {
    "contract_status": "insufficient_input",
    "missing_parameters": [
      "current_a",
      "sample_mass_g",
      "time_unit",
      "voltage_unit"
    ],
    "review_required": true,
    "status": "needs_review"
  }
}
```

边界：

- EIS 只做 Nyquist 几何估计，不是等效电路拟合。
- GCD 为全曲线积分，不等于可逆比容量；正式结论需区分充放电支路和截止条件。
- 缺失必要参数时保持 needs_review / insufficient_input。

证据：`docs/MATERIALS_ANALYSIS_CONTRACT.md`

## 4. 异常任务与人工复核

- ID：`demo_d_review_boundary`
- 状态：`ready_with_restrictions`
- 就绪：是

执行步骤：

- 缺参时返回 needs_review，不生成无依据数值。
- 在临时 SQLite 中检查任务状态与恢复行为。
- 在隔离 ELN 根中创建记录、审批、加载、搜索并保留修订。

实际结果：

```json
{
  "eln": {
    "approval": "ok",
    "created": "ok",
    "isolated_database": true,
    "loaded": "ok",
    "search": "ok"
  },
  "job_ok": true,
  "job_summary": {
    "events_observed": 9,
    "jobs_created": 4,
    "max_attempts_exhaustion_code": "stale_attempts_exhausted"
  },
  "missing_inputs": {
    "contract_status": "insufficient_input",
    "missing_parameters": [
      "current_a",
      "sample_mass_g",
      "time_unit",
      "voltage_unit"
    ],
    "review_required": true,
    "status": "needs_review"
  },
  "review_ok": true,
  "review_summary": {
    "corrected_sha256": "293604a2cebec4f5721a60df1469bf1edbd1d585aa9f824f44ad334eeb506ce7",
    "idempotent_repeat": true,
    "parent_sha256": "fa8d7348d299742f6aafa83f942c7f005308a8664b69ffc053e89f7a2e2841a7",
    "review_id": "rev_564562422ae17acc0fd5",
    "revision_id": "revcorr_20261229T060732Z_b5ca367a8bfcd3",
    "training_manifest_lines": 1
  }
}
```

边界：

- 所有失败恢复与人工修订证据均来自临时或隔离数据库。
- 人工复核入口可用不代表结果已获领域专家最终确认。

证据：`data/reports/wp7/stage18/stage18_acceptance.json`、`data/reports/wp7/stage18/stage18_e2e_matrix.json`、`data/reports/wp7/stage18/stage18_trace_audit.json`、`data/reports/wp7/stage18/stage18_job_recovery_audit.json`、`data/reports/wp7/stage18/stage18_review_revision_audit.json`
