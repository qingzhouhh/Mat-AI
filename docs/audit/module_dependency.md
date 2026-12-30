# 模块依赖审计

审计快照：`f2dc0b7`

## 1. 运行链路

```mermaid
flowchart LR
    Web[Studio / Chat / Demo] --> API[agent.api:app]
    Codex[Codex / MCP Client] --> MCP[7 MCP Servers / 41 tools]
    CLI[CLI / Python] --> Core[MaterialsAgent]

    API --> Jobs[Job Store]
    Jobs --> Workers[cpu / model / vision / gpu Workers]
    Workers --> Core
    Workers --> MCP

    Core --> Registry[Tool Registry / Contracts]
    Registry --> MCP
    MCP --> Stores[Trace / Review / Artifact / Job Store]
    MCP --> Assets[Models / Data / External Services]
    External[llama-server / OCR socket / Plottracer socket] --> Agents[Agent & MatCurvs]
```

图中 `MCP` 是逻辑节点，实际由 7 个独立模块和端口组成。MatCurvs 与 Document 既能被 Agent 通过 Job/Worker 调用，也能由 MCP 客户端直接调用。

## 2. 目标目录内的静态依赖

以下关系来自 Python 静态导入和函数内延迟导入，不包含测试代码。

| 来源 | 主要内部依赖 | 说明 |
| --- | --- | --- |
| `agent/api.py` | `agent.artifacts`、`agent.job_store`、`agent.review_store`、`agent.runtime_contract`、`agent.security`、`agent.service_queue`、`agent.tool_registry`、`agent.trace_store` | 只负责 HTTP、鉴权、任务写入、读取和产物访问 |
| `agent/worker.py` | `agent.core`、`agent.paper_processor`、`agent.tool_registry`、`mcp_servers.matcurvs_tool`、`mcp_servers.document_tool`、`mcp_servers.literature`、`mcp_servers.materials_calc` | Worker 直接持有生产任务与训练任务处理器 |
| `agent/core.py` | `mcp_servers.structure`；其余工具通过 `Tool Registry` 动态调用 | 静态 MCP 依赖较少，但业务路由大量内嵌在 Core |
| `agent/request_router.py` | `agent.service_queue` | 只做保守资源路由，不读取附件、不调用模型 |
| `mcp_servers/matcurvs_tool.py` | `matcurvs_patch.*`、`agent.service_queue`、`agent.research_readiness`、`mcp_servers.document_tool`、`mcp_servers.materials_calc`、曲线辅助模块 | 一个入口同时承担 MCP 契约、规则编排、降级和跨领域 fallback |
| `mcp_servers/document_tool.py` | `agent.chart_analyzer`、`agent.paper_processor`、`agent.retriever`、`matcurvs_patch.plottracer_adapter`、`mcp_servers.materials_calc` | PDF 链路可直接调用 Plottracer 适配层和材料计算工具 |
| `mcp_servers/materials_calc.py` | `agent.numeric`、`agent.materials_metrics`、`agent.electrochem_metrics`、`agent.xps_analysis`、`agent.xrd_phase_db`、`agent.service_queue` | 确定性分析工具与 Agent 分析模块共享实现 |
| `matcurvs_patch/foreground_engine.py` | `inference_runtime`、`curve_tracer`、`lite_engine`、`runtime_paths` | 前景模型调用与 Lite 候选处理耦合 |
| `matcurvs_patch/precision_engine.py` | `embedding_model`、`inference_runtime`、`lite_engine`、`runtime_paths` | 模型加载、候选输出和 Lite 辅助处理耦合 |
| `matcurvs_patch/curve_count_cv.py` | `inference_runtime`、`lite_engine`、`runtime_paths` | 计数规则直接依赖 Lite 引擎 |
| `matcurvs_patch/official_pipeline.py` | `agent.service_queue`、`lite_engine`、`runtime_paths` | 存在 `matcurvs_patch -> agent` 的反向依赖 |
| `matcurvs_patch/plottracer_adapter.py` | `agent.service_queue`、`inference_runtime`、`lite_engine`、`runtime_paths` | 同上，服务并发控制位于 Agent 包 |

## 3. MatCurvs 内部依赖

```mermaid
flowchart TB
    MCP[matcurvs_tool.py] --> Runtime[inference_runtime.py]
    MCP --> Paths[runtime_paths.py]
    MCP --> VisionCompat[vision_compat.py]
    MCP --> Priors[characterization_priors.py]
    MCP --> Fg[foreground_engine.py]
    MCP --> Prec[precision_engine.py]
    MCP --> Lite[lite_engine.py]
    MCP --> CV[curve_count_cv.py]
    MCP --> Ink[ink_router.py]
    MCP --> Ranker[evidence_ranker.py]
    MCP --> Plot[plottracer_adapter.py]
    MCP --> Official[official_pipeline.py]
    MCP --> Post[postprocess.py]

    Fg --> Runtime
    Fg --> Lite
    Fg --> Tracer[curve_tracer.py]
    Prec --> Runtime
    Prec --> Lite
    Prec --> Embed[embedding_model.py]
    Embed --> Center[centerline_model.py]
    CV --> Runtime
    CV --> Lite
    Plot --> Runtime
    Plot --> Lite
    Official --> Lite

    Plot --> Queue[agent.service_queue]
    Official --> Queue
```

`matcurvs_patch` 内有两个方向性不同的依赖组：

1. 推理与提取模块依赖 `inference_runtime`、`lite_engine` 和路径解析。
2. `plottracer_adapter` 与 `official_pipeline` 反向依赖 `agent.service_queue` 获取并发槽位。

## 4. 跨领域依赖和潜在环

| 关系 | 当前事实 | 影响 |
| --- | --- | --- |
| MatCurvs -> Document | `matcurvs_tool.py` 在 fallback 中导入 `document_tool` | 原本独立的两个 MCP 领域形成单向依赖 |
| MatCurvs -> Materials Calc | `matcurvs_tool.py` 在峰值和图像路径中导入 `materials_calc` | MatCurvs 可直接进入另一 MCP Server 实现 |
| Document -> MatCurvs Patch | `document_tool.py` 导入 `plottracer_adapter` | PDF 领域可调用曲线追踪，但不经过 MatCurvs MCP 契约 |
| Worker -> 两个 MCP 模块 | Worker 同时导入 `matcurvs_tool` 和 `document_tool` | Worker 知道具体工具实现，而非只通过统一注册表 |
| MatCurvs Patch -> Agent | `plottracer_adapter`、`official_pipeline` 导入 `agent.service_queue` | 独立复用 MatCurvs 时必须同时携带 Agent 包 |

当前没有形成同名模块的直接循环，因为 `document_tool.py` 明确避免导入 `matcurvs_tool.py`。但逻辑依赖已经双向跨域，后续修改容易引入初始化顺序和测试隔离问题。

## 5. 模型加载与缓存分布

当前模型缓存分布在三个位置，并由 `matcurvs_patch/inference_runtime.py` 的全局锁和 evictor 注册机制协调：

| 缓存 | 位置 | 内容 |
| --- | --- | --- |
| `_VISION_CACHE` | `mcp_servers/matcurvs_tool.py` | Qwen-VL 视觉模型与 processor |
| `_CACHE` | `matcurvs_patch/foreground_engine.py` | Foreground Mask2Former checkpoint |
| `_MODEL_CACHE` | `matcurvs_patch/precision_engine.py` | Embedding / Centerline checkpoint |

统一部分是：

- `MODEL_INFERENCE_LOCK`：串行保护 GPU 模型加载和关键切换。
- `register_cuda_cache_evictor` / `evict_cuda_caches`：显存切换前释放缓存。
- `cuda_context_poisoned` / `note_cuda_error`：显存或 CUDA context 出错后阻止继续使用 GPU。
- `vision_compat.probe_gpu_memory_integrity`：GPU 内存回环探针。

尚未统一的部分是：

- 没有单一的 Model Registry 或 Inference Adapter。
- 缓存键没有统一携带模型 ID、checkpoint SHA 和配置摘要。
- 没有一个公共加载器同时负责版本检查、设备选择、健康检查、卸载和延迟记录。

## 6. 配置依赖

`config.json` 有 6 个顶层段、96 个叶子配置项；`config.example.json` 同样有 96 项。两者结构一致，但环境路径、GPU 层数、线程数不同，这是部署差异。

需要注意的隐式默认值：

- `matcurvs.use_evidence_fusion` 未写入配置文件，由 `DEFAULT_CFG` 提供 `true`。
- `matcurvs.instance_router_enabled` 在配置文件中为 `true`，但代码默认值为 `false`。
- `matcurvs.use_postprocess` 在配置文件中为 `false`，但代码默认值为 `true`。
- `matcurvs.use_legend_mask` 未写入配置文件，由代码默认值 `true` 提供。
- `matcurvs.use_marker_hints` 未写入配置文件，由代码默认值 `false` 提供。
- `matcurvs.plottracer_total_timeout_sec` 未写入配置文件，由代码默认值 `45.0` 提供。

因此，部署行为不能只看 `config.json`。阶段 1 拆分时不得顺手改变这些有效值。

## 7. 阶段 1 兼容边界

阶段 1 只移动职责，不改变算法。至少保留以下边界：

1. `mcp_servers/matcurvs_tool.py` 继续导出 6 个 MCP 工具及现有的 `TOOLS` 映射。
2. 工具参数名、默认值、返回字典中的 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required`、`degradation_reasons` 和 artifact 路径保持兼容。
3. `matcurvs_patch.*` 中被 `matcurvs_tool.py`、`document_tool.py` 和测试直接导入的函数名保持可用；迁移后可以用兼容导出转发。
4. `MODEL_INFERENCE_LOCK`、缓存清理和 CUDA poison 保护不能因拆分失效。
5. 降级链必须在相同输入和故障条件下选择相同路径，不能因模块拆分改变重试或 fallback 顺序。
6. `matcurvs_patch` 的新模块不应继续新增对 `agent.*` 的依赖；`service_slot` 应通过注入或移到中立运行时层解决。

## 8. 依赖整改顺序

1. 先建立行为快照和导入兼容测试，锁定 6 个 MCP 工具及主要内部入口。
2. 将 GPU 锁、缓存注册、探针和设备选择集中到统一运行时；不改变现有锁粒度。
3. 将 `matcurvs_tool.py` 的语义、校准、融合、导出和降级逻辑拆为纯函数模块。
4. 解除 `matcurvs_patch -> agent.service_queue` 依赖，改为依赖中立接口。
5. 最后再处理 MCP 间 fallback 和 Worker 直接导入具体工具的问题。
