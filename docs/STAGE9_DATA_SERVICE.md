# Stage 9 材料数据统一查询层

Stage 9.3 在本地实现了 Materials Project、JARVIS 和 Starrydata2 三个只读 Adapter，以及统一的 `MaterialsDataService` 查询入口。它复用阶段 9.2.3 的 External Dataset Registry 和已审计资产，不下载数据、不修改原始文件，也不进入训练流程。MCP Tool Registry 可以登记这些受策略控制的 Adapter，但注册不等于获得读取或生产暴露授权；默认生产模式仍会 fail-closed。

## 1. 当前访问策略

服务默认使用 `production` 模式。该模式会严格检查 Registry 中的 `license_verified` 和 `service_exposure_allowed`；任一条件未明确批准就返回 `blocked_by_access_policy`，并且不会读取本地资产。

当前三个来源均未获准生产暴露，因此默认调用全部被阻断。本地审计可使用显式 `local_audit` 模式：

```python
from materials_data_service import MaterialsDataService

service = MaterialsDataService(
    project_root=".",
    access_mode="local_audit",
)
result = service.query_material(
    "mp-aaahikhk",
    sources="materials_project",
    trace_id="local-audit-demo",
)
```

`local_audit` 只用于已隔离的本地验证。响应会保留 `local_audit_only`、`service_exposure_not_authorized`，以及未完成许可时的 `license_review_required`。该模式不会改变 Registry，也不会把结果暴露为生产服务。

当前状态保持：

- `service_ready=false`
- `licensed_ingestion_ready=false`
- `training_ready=false`
- `production_exposure=false`
- `release_ready=false`

### 1.1 任务入口与工具映射

| 来源 | 服务侧查询入口 | 已登记的工具 | 对应任务与边界 |
| --- | --- | --- | --- |
| Materials Project | `query_material` / `get_material_properties` / `get_crystal_structure` | `query_materials_data` | `material_property` 和多源证据任务中的本地审计查询；不等于 Studio 的在线 MP 页面 |
| JARVIS | `query_material` / `get_material_properties` / `get_crystal_structure` | `query_jarvis_material`、`query_materials_data` | 按 `JVASP-*` 或化学式查询本地 JDFT-3D 元数据与性质，用于 `material_property`、跨库证据 QA；不进入 RAG 索引，也不直接并入 BandGap 训练标签 |
| Starrydata2 | `query_experimental_curves` / `query_material` | `query_starrydata2_curves`、`query_materials_data` | 查询 BatteryMaterials 实验曲线及论文/样品上下文，用于曲线分析、实验与计算对比、多源证据 QA；不作为图像级真值或 BandGap 标签 |

任务路由只有在用户明确提到本地 MP、JARVIS、`JVASP` 或 Starrydata2 时才进入上述本地数据工具；普通的 `mp-*`、化学式筛选和材料对比仍走在线 Materials Project 查询。Studio 的“MP 材料库”页面调用 `discover_materials` 和 `compare_materials`，因此展示的是在线 Materials Project API 结果，不是本文件描述的本地 `summary.jsonl` 审计副本。

## 2. 可用入口

| 方法 | 作用 | 当前支持来源 |
| --- | --- | --- |
| `query_material(identifier, sources=...)` | 按标识或化学式查询材料记录 | Materials Project、JARVIS、Starrydata2 |
| `get_material_properties(material_id, properties=..., sources=...)` | 查询数值或布尔性质 | Materials Project、JARVIS |
| `get_crystal_structure(material_id, source=...)` | 返回带单位说明的结构对象 | Materials Project、JARVIS |
| `query_experimental_curves(material, property=..., source="starrydata2")` | 查询实验曲线及论文、样品上下文 | Starrydata2 |
| `compare_computed_and_experimental(...)` | 比较计算值和实验记录 | Materials Project → Starrydata2 |
| `source_access(source=...)` | 查看 Registry 访问判定和告警 | 全部受支持来源 |

每条记录统一保留以下字段：

```text
material_id
source
source_version
property
value
unit
structure
calculation_method
experimental_conditions
provenance
warnings
trace_id
details
```

响应根对象包含 `ok`、`status`、`access_mode`、`trace_id`、`query`、`records`、`warnings`、`provenance` 和 `metadata`。Provenance 只使用项目相对路径，不输出本机绝对路径。

## 3. 数据源边界

### Materials Project

- 读取 `data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl`。
- 保留 `band_gap`、`energy_above_hull`、`formation_energy_per_atom`、`density`、`volume`、`total_magnetization`、`is_stable`、`is_metal` 等字段的原始语义和单位。
- `source_version` 优先使用记录内的 `builder_meta.database_version`。
- 结构字段按原始 pymatgen 结构字典返回，不重算坐标。
- Materials Project 许可尚未确认，因此当前只允许 `local_audit`。

### JARVIS

- 只读取已审查的 `jdft_3d-12-12-2022.json.zip`，不合并 D3、CFID 或其他 JARVIS 版本。
- `reference` 中的 `mp-*` 只作为跨来源提示，不自动视为 Materials Project 同一材料。
- `optb88vdw_bandgap`、`mbj_bandgap` 等保留原始功能名和单位。
- `ehull` 的单位语义尚未确认：`details.raw_value` 保留原值，但归一化 `value=null`、`unit="pending_review"`，并附带 `unit_semantics_pending_review`。
- 结构转换统一输出晶格矩阵、站点、坐标模式和单位；原始坐标是笛卡尔坐标时标记为 `cartesian` / `angstrom`。

### Starrydata2

- 只读取阶段 9.2.2 的 BatteryMaterials 隔离 staging。
- `material_id` 使用论文内样品键 `SID:sample_id`；`composition` 原样保留，例如 `Li|S`。它是来源组成标记，不等同于严格化学式。
- 曲线保留 `prop_x`、`prop_y`、`unit_x`、`unit_y` 以及原始 x/y 数组，不转换单位，也不做基线扣除或峰拟合。
- 查询结果按 SID 关联论文 DOI、标题和样品条件；缺少关联时返回明确告警。
- staging 不包含原始论文图片或独立人工标注，本服务也不会补造这些资产。

## 4. 跨来源比较

`compare_computed_and_experimental` 要求调用方明确给出计算材料 ID 和实验样品键，不按化学式猜测实体对应关系。

实验记录如果是一整条曲线，服务不会擅自计算均值、极值或峰高来替代标量。此时返回：

- `status="needs_review"`
- `comparison.comparable=false`
- `comparison.reason="experimental_records_are_curves_not_scalar_values"`

只有双方都存在标量数值且单位字符串一致时，服务才会计算差值。单位不一致时不做隐式换算。

## 5. 派生查询缓存

真实数据探针会在本地生成两个只读派生缓存：

- `data/external/derived/stage9_3/materials_project_summary_index.sqlite`：材料 ID、化学式到 JSONL 字节偏移。
- `data/external/derived/stage9_3/jarvis_jdft3d_record_cache.sqlite`：JARVIS `jid` 到压缩原始记录的索引。

缓存记录源文件大小和修改时间。源文件变化后会原子重建，不修改原始资产。缓存位于被 Git 忽略的 `data/`，不随源码分发，也不能替代原始 Manifest 和审计报告。

## 6. 运行验收入口

```bash
"$PY" scripts/run_stage9_3_acceptance.py --json
```

脚本只运行本地读取探针，在以下位置生成结果：

- `data/reports/stage9_3/stage9_3_acceptance.json`
- `data/reports/stage9_3/stage9_3_query_probe.json`
- `data/reports/stage9_3/stage9_3_implementation_report.md`

专项测试：

```bash
"$PY" -m pytest -q agent/tests/test_stage9_3_data_service.py
```

## 7. 进入生产前的剩余门禁

1. Materials Project 完成许可、商业使用、再分发和服务暴露审查。
2. JARVIS 完成 staging 和 `service_exposure_allowed` 审核，并确认 `ehull` 等单位语义。
3. Starrydata2 明确曲线服务暴露、再分发和服务运行边界，继续保持与现有训练划分隔离。
4. 完成服务化安全评审、认证、限流、审计和回滚设计后，才能决定是否注册为 MCP 工具或接入 API。
5. 任何训练接入都必须另立数据版本和划分，不得复用或修改 MatCurvs 的锁定 Holdout。
