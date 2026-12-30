# MatCurvs 依赖图与运行时关系

审计快照：`f2dc0b7`

## 1. 模块依赖图

```mermaid
flowchart LR
    subgraph Entry[入口]
        MCP[matcurvs_tool.py]
        Doc[document_tool.py]
        Worker[agent.worker]
    end

    subgraph Runtime[运行时与外部服务]
        Paths[runtime_paths.py]
        Infer[inference_runtime.py]
        Vision[vision_compat.py]
        Queue[agent.service_queue]
        OCR[OCR socket / RapidOCR]
        PlotSvc[Plottracer socket / binary]
        VisionLLM[Qwen-VL models]
    end

    subgraph Extraction[提取]
        Fg[foreground_engine.py]
        Prec[precision_engine.py]
        Lite[lite_engine.py]
        Tracer[curve_tracer.py]
        CVCount[curve_count_cv.py]
    end

    subgraph Models[模型结构]
        Embed[embedding_model.py]
        Center[centerline_model.py]
    end

    subgraph Decision[排序与仲裁]
        Ink[ink_router.py]
        Ranker[evidence_ranker.py]
        Priors[characterization_priors.py]
        Conn[curve_tracking_utils.py]
        Post[postprocess.py]
    end

    subgraph Adapters[适配与替代路径]
        PlotAd[plottracer_adapter.py]
        Official[official_pipeline.py]
    end

    MCP --> Paths
    MCP --> Infer
    MCP --> Vision
    MCP --> Fg
    MCP --> Prec
    MCP --> Lite
    MCP --> CVCount
    MCP --> Ink
    MCP --> Ranker
    MCP --> Priors
    MCP --> Conn
    MCP --> Post
    MCP --> PlotAd
    MCP --> Official

    Fg --> Infer
    Fg --> Lite
    Fg --> Tracer
    Fg --> Paths
    Prec --> Embed
    Prec --> Infer
    Prec --> Lite
    Prec --> Paths
    Embed --> Center
    CVCount --> Infer
    CVCount --> Lite
    CVCount --> Paths
    PlotAd --> Infer
    PlotAd --> Lite
    PlotAd --> Paths
    Official --> Lite
    Official --> Paths

    PlotAd --> Queue
    Official --> Queue
    MCP --> Queue
    MCP --> OCR
    MCP --> PlotSvc
    MCP --> VisionLLM
    Doc --> PlotAd
    Worker --> MCP
    Worker --> Doc
```

## 2. 运行时调用关系

### 2.1 曲线提取主入口

```text
extract_curves
  -> 图型与语义预判
  -> 计数链（配置值：cached、silhouette）
  -> 规则/CV、Lite、Foreground、Plottracer 等候选路径
  -> Axis YOLO + Paddle/Rapid OCR 坐标恢复
  -> 证据融合、候选去重与质量门禁
  -> 峰检测、图例/系列绑定和科研边界
  -> CSV / XLSX / JSON / overlay 导出
  -> 失败时 _degrade 进入受控替代路径
```

实际分支顺序由 `_build_chain`、`_try_lite_extraction`、`_degrade` 和配置共同决定，不在阶段 0 修改。

### 2.2 模型推理

| 模型/服务 | 调用位置 | 并发与缓存 | 失败回退 |
| --- | --- | --- | --- |
| Qwen3-VL / Qwen2.5-VL | `matcurvs_tool.py` | `_VISION_CACHE` + `MODEL_INFERENCE_LOCK` | 改用较轻视觉模型或规则/CV 路径 |
| Foreground | `foreground_engine.py` | `_CACHE` + evictor + `MODEL_INFERENCE_LOCK` | 使用已计算候选/无前景候选，不能伪造结果 |
| Embedding / Centerline | `precision_engine.py` | `_MODEL_CACHE` + evictor + `MODEL_INFERENCE_LOCK` | GPU context 错误可转 CPU；失败则保持基线候选 |
| Axis / Legend YOLO | `plottracer_adapter.py`、`curve_count_cv.py` | CPU 推理或模型缓存 | 几何/OCR 回退并标记来源 |
| Plottracer | `plottracer_adapter.py` | 常驻 socket/二进制，受 `service_slot` 控制 | 轻量、OpenCV 或复核路径 |
| PaddleOCR / RapidOCR | `matcurvs_tool.py` | 常驻 socket，失败可回退进程调用 | 标记 OCR 降级或继续局部标定 |
| Connection scorer | `curve_tracking_utils.py` | JSON 模型加载 | 默认连接成本 |
| Evidence ranker | `evidence_ranker.py` | JSON 模型加载，当前默认关闭 | 确定性规则权重 |

## 3. 当前反向依赖

以下两条导入打破了 `matcurvs_patch` 独立于 Agent 包的边界：

```text
matcurvs_patch/plottracer_adapter.py -> agent.service_queue.service_slot
matcurvs_patch/official_pipeline.py   -> agent.service_queue.service_slot
```

影响：

1. 单独复用 `matcurvs_patch` 时必须安装或提供 `agent` 包。
2. 运行时并发控制同时存在于 Agent 层和 MatCurvs 适配层。
3. 对 `agent.service_queue` 的测试改动会间接影响 MatCurvs 模块。

阶段 1 不应改变锁和槽位语义，应先定义中立接口，再由 Agent 运行时注入实现。

## 4. 入口间的跨模块关系

| 调用关系 | 事实 | 风险 |
| --- | --- | --- |
| `mcp_servers.matcurvs_tool -> mcp_servers.document_tool` | 图像 fallback 会调用 PDF/文档相关辅助入口 | MCP 工具边界被穿过 |
| `mcp_servers.matcurvs_tool -> mcp_servers.materials_calc` | 部分曲线/峰计算复用材料计算工具 | 注册入口与业务实现耦合 |
| `mcp_servers.document_tool -> matcurvs_patch.plottracer_adapter` | PDF Figure 链路直接调用 Axis/Plottracer 适配 | 绕过 MatCurvs MCP 契约 |
| `agent.worker -> mcp_servers.matcurvs_tool` | Worker 直接导入 3 个曲线入口 | Worker 与具体实现绑定 |
| `agent.worker -> mcp_servers.document_tool` | Worker 直接调用 PDF/图表处理 | 同上 |

## 5. GPU 健康与降级边界

当前实现包含多层保护：

1. 轻量回环探针：`scripts/check_gpu_memory_integrity.py` 调用 `vision_compat.probe_gpu_memory_integrity`。
2. 完整容量探针：`scripts/check_gpu_full_vram.py` 可在指定显存大小和轮次下检测字节翻转。
3. 运行时保护：模型加载前探测；`MODEL_INFERENCE_LOCK` 串行化关键加载与切换；evictor 释放旧缓存。
4. 故障隔离：CUDA 错误会把 context 标记为 poisoned，阻止继续使用故障设备。

这些是软件隔离和数据完整性检查，不是硬件修复。探针失败时应停止新 GPU 推理，按能力条件降级或切换节点；不能让进程继续加载大模型并假定故障已消失。

## 6. 阶段 1 目标依赖方向

目标是把 MatCurvs 变成单向依赖：

```text
MCP facade
    -> extraction / tracking / calibration / arbitration
    -> runtime adapters and model registry
    -> external model files and service sockets
```

约束如下：

- `matcurvs_patch` 不导入 `agent.*` 和 `mcp_servers.*`。
- MCP facade 只做参数、Schema、状态和 artifact 适配。
- 模型 Adapter 只负责加载、推理、设备、元数据和健康检查，不做训练。
- 连接评分、证据排序、计数和坐标校准只消费结构化对象，不再互相解析未约定的字典字符串。
- 所有旧导出先通过兼容层保留，待调用方迁移后再移除。
