# Stage 20 WP5：外部材料数据生产访问审计

- 审计状态：`wp5_audit_complete_production_access_blocked`。
- WP5 审计完成：`true`。
- 已批准生产服务暴露：`0/3`。
- 已批准外部展示或导出：`0/3`。
- 发布就绪：`false`。
- 生产状态已修改：`false`。
- 本轮执行下载或训练：`false`。
- 审计时间：`2026-12-28T10:07:00+00:00`。
- Registry 摘要：`297b6f4fe69a7126a5770e0ba27dab18515ce117c572a5b7fc1f33bf9315ba5f`。

## 结论

三个现有外部数据源目前都只允许隔离目录内的本地审计。Materials Project 的许可和复用范围尚未完成复核；JARVIS 的 JDFT-3D 数据采用 CC BY 4.0，但生产服务暴露尚未批准；Starrydata2 的官方 CSV 和曲线采用 CC BY 4.0，但原始论文图像与独立人工标注仍待单独确认。

当前没有数据源获得 `internal_production` 或 `external_exposure` 权限，生产 API、MCP 工具和外部展示均保持阻断。WP5 审计完成不等于发布门禁通过。

## 权限分级

| 数据源 | local_only | internal_research | internal_production | external_exposure | 最高已批准等级 |
| --- | --- | --- | --- | --- | --- |
| Materials Project | 允许（隔离本地审计） | 阻断：许可或使用范围待复核 | 阻断 | 阻断 | `local_only` |
| JARVIS-DFT 3D | 允许（隔离本地审计） | 许可有条件允许；项目审批未记录 | 阻断 | 阻断 | `local_only` |
| Starrydata2 | 允许（隔离本地审计） | 许可有条件允许；项目审批未记录 | 阻断 | 阻断 | `local_only` |

## 各数据源的使用范围

### Materials Project

- 版本与入口：`API contract version 0.88.5; documented database release v2026.09.28; the live API database version must be pinned with get_database_version or builder_meta when an API key is available.`；来源：https://api.materialsproject.org/。
- 允许范围：隔离目录内的本地审计查询；下载：允许但需满足条件。
- 禁止或待确认范围：许可复核；训练：待复核；评估：待复核；商业使用：待复核；再分发：待复核；细分资产 core_summary_and_property_api_records 的权利待复核；细分资产 gnome_subset 的权利待复核；细分资产 aws_raw_calculation_files 的权利待复核；生产服务暴露阻断：许可待复核；外部展示或导出阻断：内部生产访问未批准。
- 数据展示：生产服务展示 `false`；外部展示或导出 `false`。
- 商业使用与再分发：商业使用：待复核；再分发：待复核。
- 图像或标注边界：not_applicable: this review covers Materials Project structure and property tables; source-paper images are not part of the API scope.
- 官方证据：10 条；详见访问矩阵。

### JARVIS-DFT 3D

- 版本与入口：`jarvis-tools release v2024.10.30 (commit ac16eb5e6b5eb89360bcada5b1356e8144510422, published 2024-11-20); JARVIS-DFT 3D data file jdft_3d-12-12-2022.json via Figshare DOI 10.6084/m9.figshare.6815699; official database table lists 75,993 entries.`；来源：https://github.com/usnistgov/jarvis。
- 允许范围：隔离目录内的本地审计查询；下载：允许但需满足条件；训练：允许但需满足条件；评估：允许但需满足条件；商业使用：允许但需满足条件；再分发：允许但需满足条件。
- 禁止或待确认范围：细分资产 jarvis_stm_images 的权利待复核；细分资产 jarvis_raw_calculation_archives 的权利待复核；生产服务暴露阻断：未获授权；外部展示或导出阻断：内部生产访问未批准。
- 数据展示：生产服务展示 `false`；外部展示或导出 `false`。
- 商业使用与再分发：商业使用：允许但需满足条件；再分发：允许但需满足条件。
- 图像或标注边界：not_applicable_to_dft_3d_json: the reviewed JARVIS-DFT 3D table contains structures and properties; JARVIS-STM images and raw calculation archives are separate datasets requiring review.
- 官方证据：9 条；详见访问矩阵。

### Starrydata2

- 版本与入口：`GitHub dated release data-20261224 (published 2026-12-24; tag commit 0d8edce2e459727c90976cf55c589623fcdf36e7); manifest db_snapshot 2026-12-25 02:00:02 UTC+0900; Figshare monthly snapshot 20261201_starrydata2 DOI 10.6084/m9.figshare.35162644.v1.`；来源：https://github.com/starrydata/starrydata_datasets。
- 允许范围：隔离目录内的本地审计查询；下载：允许但需满足条件；训练：允许但需满足条件；评估：允许但需满足条件；商业使用：允许但需满足条件；再分发：允许但需满足条件。
- 禁止或待确认范围：图像权利待复核；细分资产 raw_paper_images 的权利待复核；细分资产 standalone_manual_annotations 的权利待复核；生产服务暴露阻断：未获授权；外部展示或导出阻断：内部生产访问未批准。
- 数据展示：生产服务展示 `false`；外部展示或导出 `false`。
- 商业使用与再分发：商业使用：允许但需满足条件；再分发：允许但需满足条件。
- 图像或标注边界：pending_review: raw paper images are not part of the official CSV release and remain subject to the original publications or separate image sources.
- 官方证据：8 条；详见访问矩阵。

## WP5.2 生产访问门禁

| 检查项 | 结果 |
| --- | --- |
| `registry_loadable` | 通过 |
| `registry_schema_valid` | 通过 |
| `catalog_loadable` | 通过 |
| `production_policy_matches_registry` | 通过 |
| `production_policy_does_not_outrun_approval_evidence` | 通过 |
| `production_surface_fails_closed_without_approval` | 通过 |
| `local_audit_policy_allows_isolated_assets` | 通过 |
| `service_uses_production_default_and_matches_policy` | 通过 |
| `mcp_tools_registered` | 通过 |
| `mcp_public_tools_hide_access_mode` | 通过 |
| `mcp_access_mode_defaults_to_production` | 通过 |
| `runtime_has_no_local_audit_override` | 通过 |
| `download_and_training_defaults_disabled` | 通过 |
| `stage9_3_boundary_consistent` | 通过 |
| `stage14_production_probes_blocked` | 通过 |
| `stage19_data_permission_gate_blocked` | 通过 |

- 服务默认访问模式：`production`。
- 当前进程环境变量 `MATERIALS_DATA_ACCESS_MODE`：未设置。
- 公开 MCP 工具不暴露 `access_mode` 参数，并默认使用 `production`。
- 将 `service_exposure_allowed` 设为 `true` 本身不足以授权暴露；还必须存在包含审批人、时间、范围和证据 ID 的 `service_exposure_approval`。

## 审批责任

| 数据源 | 许可与使用范围 | 生产服务暴露 | 外部展示或导出 | 发布纳入 |
| --- | --- | --- | --- | --- |
| Materials Project | 数据治理负责人 | 服务负责人与数据治理负责人 | 数据治理负责人、服务负责人与发布负责人 | 发布负责人（WP7） |
| JARVIS-DFT 3D | 数据治理负责人 | 服务负责人与数据治理负责人 | 数据治理负责人、服务负责人与发布负责人 | 发布负责人（WP7） |
| Starrydata2 | 数据治理负责人 | 服务负责人与数据治理负责人 | 数据治理负责人、服务负责人与发布负责人 | 发布负责人（WP7） |

## 阻断项

- `materials_project:license_review_required`
- `materials_project:training_allowed:pending_review`
- `materials_project:evaluation_allowed:pending_review`
- `materials_project:commercial_use:pending_review`
- `materials_project:redistribution:pending_review`
- `materials_project:production_exposure_not_authorized`
- `materials_project:external_exposure_not_authorized`
- `materials_project:component:core_summary_and_property_api_records:pending_review`
- `materials_project:component:gnome_subset:pending_review`
- `materials_project:component:aws_raw_calculation_files:pending_review`
- `jarvis:production_exposure_not_authorized`
- `jarvis:external_exposure_not_authorized`
- `jarvis:component:jarvis_stm_images:pending_review`
- `jarvis:component:jarvis_raw_calculation_archives:pending_review`
- `starrydata2:image_rights:pending_review`
- `starrydata2:production_exposure_not_authorized`
- `starrydata2:external_exposure_not_authorized`
- `starrydata2:component:raw_paper_images:pending_review`
- `starrydata2:component:standalone_manual_annotations:pending_review`
- `jarvis:service_exposure_not_authorized`
- `starrydata2:service_exposure_not_authorized`
- `stage19:data_source_and_permissions_blocked_for_release`

## 关闭条件

1. Materials Project：确认适用产品条款、商业使用、训练、评估和再分发范围，完成许可复核。
2. JARVIS：明确只暴露已审查的 JARVIS-DFT 3D 数据范围，完成 `ehull` 单位复核并批准服务暴露。
3. Starrydata2：保持曲线与 CSV 的使用边界，另行确认原始论文图像和独立人工标注权利，再审批服务暴露。
4. 生产服务：补充服务暴露审批对象，并完成认证、限流、日志、缓存保留和撤回机制审查。
5. 任何状态变化都必须更新共享 Registry 和证据，重新运行 WP5、Stage 19 及 WP7；发布前仍需正式 Release Manifest 和人工发布审批。

## 复现

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp5_audit.py --overwrite --json
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp5_data_access.py
```

生成文件：

- `docs/release/stage20/wp5_data_access/wp5_1_source_rights_audit.json`
- `docs/release/stage20/wp5_data_access/wp5_2_production_gate_audit.json`
- `docs/release/stage20/wp5_data_access/wp5_3_acceptance.json`
- `docs/release/stage20/data_source_access_matrix.json`
- `docs/release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md`
