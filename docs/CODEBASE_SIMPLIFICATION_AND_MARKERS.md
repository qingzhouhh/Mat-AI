# 代码精简、模块拆分与官方差异标记

本文记录当前代码的可维护性审计、已完成的低风险精简、后续拆分建议，以及
项目代码中的日期/作者/官方差异标记规范。

## 1. 审计原则

优先处理：

- 重复工具说明或重复契约；
- 运行时不会使用的死代码；
- 一个文件承担多个独立领域；
- 实验代码和 production 路径混杂；
- 与官方 MatCurvs 不同但缺少醒目标记的逻辑。

不为了“代码短”而删除：

- 质量门禁；
- fallback provenance；
- timeout/Max Try；
- 坐标空间判断；
- 人类复核队列；
- 未通过 promotion gate 的负面实验记录；
- 官方 checkout 的原始实现。

## 2. 当前模块规模

最大的运行时代码：

| 模块 | 行数 | 主要问题 |
| --- | ---: | --- |
| `mcp_servers/matcurvs_tool.py` | 18,692 | 提取、计数、语义、OCR、峰、缓存、导出混在一起 |
| `agent/core.py` | 5,695 | prompt、路由、tool loop、答案模板、verifier |
| `agent/worker.py` | 3,607 | 多类 handler、进程控制、artifact、训练调度混在一起 |
| `mcp_servers/document_tool.py` | 3,206 | PDF parser、figure、panel、curve、bundle 混在一起 |
| `mcp_servers/materials_calc.py` | 3,022 | 成分、单位、晶体、XRD、图像、DFT/MD、曲线 QA |
| `agent/api.py` | 1,742 | auth、job、upload、artifact、metrics、demo |
| `agent/job_store.py` | 1,137 | schema、迁移、CRUD、claim、retry、events |
| `agent/review_revision.py` | 764 | 结构化修正、不可变 revision、training manifest |

这些文件并不都应当立刻拆。正确方法是先建立 facade 和测试，再移动实现。

## 3. 已完成的低风险精简

### 3.1 删除重复的旧版 tool normalizer

`agent/contracts.py` 中原来的 `normalize_tool_result()` 没有任何调用方。
当前唯一实现位于：

```text
agent/tool_contracts.py::normalize_tool_result
```

旧函数已删除，避免两套 error/status 语义漂移。

### 3.2 planner 工具说明只保留一份

`agent/core.py` 以前硬编码 18 个工具介绍，同时 `register_all()` 又注入另一份
registry 工具说明（后续扩展到当前 41 个工具）。这会造成：

- 新旧工具名不一致；
- timeout/policy 不一致；
- 添加工具时忘记修改 prompt。

现在：

```text
planner 通用规则 -> agent/core.py
工具名称/描述/policy -> deploy/mcp_registry.json
```

不再维护第二份手写工具清单。

### 3.3 工具懒加载

`agent/tool_registry.py::LazyTool` 只在实际调用时 import 对应 server module。

当前 registry 为 41 个工具；`LazyTool` 仍只在实际调用时 import 对应 server
module，避免启动时一次性加载所有模型与依赖。


### 3.4 常驻 Agent 服务

`agent/agent_service.py` 复用 `MaterialsAgent`、registry 和模块缓存：

```text
首个 job：约 1.9s
同服务后续缓存 job：约 0.4-0.7s
```

### 3.5 工具 transport 可切换

```bash
MATERIAL_AGENT_TOOL_TRANSPORT=inprocess
MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http
MATERIAL_AGENT_TOOL_TRANSPORT=auto
```

天然支持进程内、MCP HTTP 和读操作 fallback。

### 3.6 静态检查发现的未使用代码

已清理：

- `tool_registry.py` 未使用的 `asyncio` import；
- 无调用方的 `build_runtime_registry_sync()`；
- `materials_calc.py` 未使用的 `io` import；
- `property.py` 未使用的局部 `numpy` import。

`__future__.annotations` 的 AST “未使用”报告属于正常语法导入，不删除。

### 3.7 八类专业分析器低风险拆分

八类科研图型差异已拆到独立模块：

```text
agent/analyzers/base.py
agent/analyzers/registry.py
agent/analyzers/xrd.py / raman.py / xps.py / eis.py / gcd.py / cv.py / uvvis.py / micrograph.py
```

`agent/chart_analyzer.py` 和旧 `analyze_curve_file` / `analyze_image` 扁平字段
保持兼容，新结果追加统一 `family_analysis` 契约。这个拆分解决的是图型规则、
拒绝条件和科研可用性输出耦合，没有把 `mcp_servers/matcurvs_tool.py` 的
18,692 行单体一次性机械搬运；提取、OCR、Plottracer 与缓存仍需按第 7 节
的失败域逐步拆分。

## 4. 标记规范

统一格式：

```python
# ##YYYYMMDD qing.zhou [TAG] 说明
```

标签：

| 标签 | 含义 |
| --- | --- |
| `[OFFICIAL-DIFF]` | 与官方 MatCurvs/MatDeplot 行为不同 |
| `[PROJECT-ONLY]` | 官方没有的 Agent/MCP/API/runtime |
| `[HARD-PATH]` | 容易改坏、需要关注顺序/坐标/并发/重试 |
| `[FALLBACK]` | 官方能力不可用时的替代路径 |
| `[EXPERIMENTAL]` | 研究或负结果，不应默认替换生产路径 |
| `[PROMOTION-GATED]` | 只有验证集和独立 hold 通过才能上线 |
| `[SIMPLIFY]` | 为减少重复或死代码而做的维护改动 |

日期是功能/修复首次引入或整理日期，不表示 git commit 日期。

作者标记为项目维护者：

```text
qing.zhou
```

## 5. 已加标记的运行时文件

### Agent/runtime

```text
agent/core.py
agent/api.py
agent/job_store.py
agent/worker.py
agent/agent_service.py
agent/tool_contracts.py
agent/tool_registry.py
agent/chart_analyzer.py
agent/research_readiness.py
agent/review_revision.py
agent/secret_safety.py
agent/service_queue.py
agent/retention.py
agent/review_store.py
agent/xrd_phase_match.py
agent/xps_analysis.py
agent/electrochem_metrics.py
agent/micrograph_fibers.py
agent/analyzers/
```

Shared browser adapters live under `web/assets/`; the research-readiness and
review renderer is `web/assets/mat-ai-research-readiness.js`.

### MCP

```text
mcp_servers/matcurvs_tool.py
mcp_servers/document_tool.py
mcp_servers/materials_calc.py
mcp_servers/_compat.py
scripts/run_mcp_http.py
```

### MatCurvs project patches

```text
matcurvs_patch/lite_engine.py
matcurvs_patch/plottracer_adapter.py
matcurvs_patch/curve_tracer.py
matcurvs_patch/curve_count_cv.py
matcurvs_patch/postprocess.py
matcurvs_patch/official_pipeline.py
matcurvs_patch/ink_router.py
matcurvs_patch/precision_engine.py
matcurvs_patch/foreground_engine.py
matcurvs_patch/centerline_model.py
matcurvs_patch/embedding_model.py
matcurvs_patch/crossing_repair.py
```

## 6. 官方差异地图

### 6.1 官方 MatCurvs 已有

- axis/legend YOLO；
- Mask2Former-style foreground；
- Qwen curve count；
- KMeans separation；
- skeleton/polyline；
- OCR calibration；
- JSON/XLSX output；
- PDF/document pipeline 的代码框架。

### 6.2 本项目新增或替代

| 能力 | 项目文件 | 官方差异 |
| --- | --- | --- |
| Plottracer extraction | `matcurvs_patch/plottracer_adapter.py` | 官方没有 |
| Axis YOLO rescue/remove-grid | adapter + matcurvs tool | 官方失败不 rescue |
| raster origin correction | adapter | 项目验证得到 `(-1,-1)` |
| Lite engine | `lite_engine.py` | 无权重 CPU fallback |
| adaptive graph tracer | `curve_tracer.py` | 替代单一 KMeans 失败样本 |
| CV count | `curve_count_cv.py` | 新独立计数信号 |
| Qwen3 count/consensus | matcurvs tool | 官方主要 Qwen2.5 |
| foreground alternative | `foreground_engine.py` | 公开 L1 训练，非官方权重 |
| ink-support router | `ink_router.py` | 官方没有候选切换 |
| precision extraction | `precision_engine.py` | 实验分支 |
| centerline/embedding | patch models | 官方没有实例 identity 头 |
| semantic label binding | matcurvs tool | 官方没有标签置信度 |
| trajectory cache | matcurvs tool | 官方没有 |
| PDF alternative workflow | document tool | caption + Axis routing fallback |
| deterministic curve QA | materials calc/chart analyzer | 官方不做材料 QA |
| research readiness + human review UI | `agent/research_readiness.py`, `web/assets/mat-ai-research-readiness.js` | 官方只给提取 JSON，不区分科研可用范围，也没有复核闭环 |
| Agent/MCP/runtime | agent 目录 | 官方完全没有 |

## 7. 优先拆分建议

### P1：`mcp_servers/matcurvs_tool.py`

目标结构：

```text
mcp_servers/matcurvs/
├── facade.py          # extract_curves 对外入口
├── config.py          # config/cache/checkpoint
├── counting.py        # Qwen2.5/Qwen3/CV consensus
├── semantics.py       # OCR、series binding、phase legend
├── extraction.py      # official/plottracer/lite cascade
├── calibration.py     # axis mapping、quality gate
├── peaks.py           # peak confidence/analysis
├── exports.py         # CSV/XLSX/JSON
└── server.py          # MCP registration
```

迁移方式：

1. 保留 `matcurvs_tool.py` 作为 facade；
2. 先移动无状态函数；
3. 再移动 cache/count；
4. 最后移动 extraction cascade；
5. 每一步跑 MCP tool contract 和真实图片 smoke。

不要直接按函数数量平均拆，按状态和失败域拆。

### P1：`agent/worker.py`

目标：

```text
agent/handlers/
├── chat.py
├── document.py
├── matcurvs.py
├── retrieval.py
├── maintenance.py
└── training.py

agent/process_runtime.py
├── child_timeout
├── heartbeat
├── cancel
└── artifact registration
```

理由：

- chat handler 与训练 handler 生命周期完全不同；
- 当前文件 3,607 行，阅读时很难快速定位；
- 训练脚本参数校验占了大量重复代码。

### P1：`mcp_servers/document_tool.py`

建议拆分：

```text
document/
├── pymupdf_parser.py
├── mineru_backend.py
├── docling_backend.py
├── captions.py
├── panels.py
├── figure_selection.py
├── curve_workflow.py
└── artifacts.py
```

### P1：`mcp_servers/materials_calc.py`

建议拆分：

```text
calc/
├── composition.py
├── validators.py
├── crystal.py
├── xrd.py
├── images.py
├── interfaces.py
└── curve_qa.py
```

### P2：`agent/api.py`

建议 FastAPI router：

```text
api/routes/
├── health.py
├── jobs.py
├── chat.py
├── artifacts.py
├── traces.py
└── registry.py
```

同时把 `submit_job()` 里重复的 operator-only `if` 改成集合驱动权限检查。

### P2：`agent/core.py`

建议：

```text
agent/prompts.py
agent/routes.py
agent/tool_loop.py
agent/answer_builder.py
agent/verifier.py
```

当前具体工具说明已经移出，下一步可拆路由和答案模板。

### P2：研究脚本目录

建议：

```text
scripts/runtime/
scripts/experiments/
scripts/training/
scripts/audit/
```

当前 `scripts/` 同时有 production helper、训练、一次性评估和实验脚本，文件名
可读但目录层级不够清楚。移动时要同步 docs 和 paths，不能一次全搬。

## 8. 不建议“精简”的内容

- `matcurvs_repo/`：官方 reference，不作为项目重构对象；
- `training_runs/`、`data/`、`eval/`：运行资产，不是源码包；
- quality gate 和 review queue；
- `degraded` 与 official 的区分；
- retry 与 fallback 的区分；
- `coordinate_space`；
- timeout、Max Try、total deadline；
- artifact hash/provenance；
- 未上线实验的负结果。

## 9. 推荐展示方式

面试展示按目录讲：

```text
1. 对外入口：API/HTML/MCP
2. Agent 编排：core + registry + contracts
3. 可靠运行：job_store + worker + agent_service
4. 工具实现：7 MCP servers
5. MatCurvs 优化：matcurvs_patch
6. 数据/训练：scripts + training_runs
7. 证据：eval + docs
```

讲官方差异时只说有标记的入口：

- `[OFFICIAL-DIFF]`；
- 为什么官方不可用；
- 项目替代是什么；
- 验证收益；
- 不能声称什么。

## 10. 验证要求

任何拆分 PR 必须：

```bash
PYTHONPATH=. python -m pytest agent/tests -q
python scripts/check_mcp_stack.py
python scripts/verify_single_host_runtime.py
```

至少保留一个真实图片缓存命中和一个未命中 smoke。

移动模块时通过 facade re-export 保持旧 import 路径，先验证，再删除兼容层。
