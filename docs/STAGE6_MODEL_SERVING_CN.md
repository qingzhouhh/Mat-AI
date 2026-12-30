# 阶段六：统一模型推理服务

阶段六把在线模型调用收口到一层轻量服务，负责校验模型文件、加载适配器、统一输出、记录 Trace、处理降级和仲裁。模型结构、权重训练和任务专用后处理仍留在各自模块中。

## 1. 调用链路

```text
Agent / Tool
    |
    v
ModelServingRuntime
    |-- ModelRegistry：路径、大小、SHA-256
    |-- ModelRuntime：统一加载与冷/热缓存统计
    |-- ModelAdapter：load / predict / normalize_output / health_check
    |-- normalize_model_output：JSON 安全和统一置信度
    |-- EvidenceArbitrator：独立来源仲裁
    |-- Trace：请求、哈希、延迟、设备、降级、错误和复核状态
    v
ModelInferenceResult
```

核心代码：

| 文件 | 职责 |
| --- | --- |
| `matcurvs_patch/runtime/model_contracts.py` | `ModelSpec`、`ModelInferenceRequest`、`ModelInferenceResult` 和稳定错误码 |
| `matcurvs_patch/runtime/model_registry.py` | 读取模型清单、解析项目内路径、校验文件大小和 SHA-256 |
| `matcurvs_patch/runtime/model_runtime.py` | 统一加载入口、适配器基类、冷加载和热命中统计 |
| `matcurvs_patch/runtime/model_serving.py` | 注册适配器、在线推理、输出归一化、降级和 Trace |
| `matcurvs_patch/runtime/model_arbitration.py` | 独立于曲线算法的模型证据仲裁 |
| `matcurvs_patch/runtime/gpu_manager.py` | GPU 可用性、释放缓存和完整性探针 |

## 2. 模型注册与完整性

`ModelRegistry.from_manifest()` 读取 `deploy/model_assets.manifest.json`。注册信息只包含运行所需字段：

```json
{
  "model_id": "matcurvs-axis-yolo",
  "task": "axis_detection",
  "model_type": "object_detection",
  "paths": ["models/axisLine.pt"],
  "sha256": "...",
  "version": "v1",
  "device": "cpu",
  "status": "production"
}
```

路径只接受项目相对路径，拒绝绝对路径和 `..`。`resolve()` 返回以下状态之一：

| 状态 | 含义 |
| --- | --- |
| `ok` | 找到资产，且已声明的检查通过 |
| `missing` | 所有候选路径都不存在 |
| `size_mismatch` | 文件或目录大小与清单不一致 |
| `hash_mismatch` | 单文件 SHA-256 与清单不一致 |
| `hash_requires_single_file` | 目录资产声明了单文件 SHA-256 |
| `unsupported_file_type` | 命中的路径既不是文件也不是目录 |

`ModelRuntime.load()` 也支持 `expected_sha256` 和 `expected_bytes`。校验发生在加载器调用之前；不匹配时抛出 `ModelIntegrityError`，不会把失败结果记成成功加载。大文件只计算一次 SHA-256，后续加载复用按路径、修改时间和大小缓存的指纹。

模型文件缺失、大小不符或哈希不符时，应准备正确资产或使用明确登记的 fallback，不能继续把旧模型结果标成目标模型。

## 3. 推理接口与输出

所有模型适配器实现同一个接口：

```python
class ModelAdapter:
    def load(self, config): ...
    def predict(self, inputs): ...
    def normalize_output(self, outputs): ...
    def get_metadata(self): ...
    def health_check(self): ...
```

`normalize_output()` 默认保持原值，模型适配器只处理确实属于该模型的特殊结构。随后 `normalize_model_output()` 统一保证：

- 返回 `prediction` 是 JSON 安全结构；
- NumPy 数组、PyTorch 张量和常见图片对象可转换为稳定结构；
- `NaN`、无穷值、`None` 和无法表达的对象判为 `invalid_model_output`；
- 置信度从 `confidence`、`score` 或 `probability` 读取到 `[0, 1]`；
- 越界置信度会被裁剪并写入 `warnings`；
- 输出包含 `confidence`、`agreement_key` 和 `review_required`。

`ModelInferenceResult` 的顶层字段固定，包括：

```json
{
  "status": "ok | degraded | needs_review | error",
  "trace_id": "mtrace_...",
  "model_id": "...",
  "model_version": "v1",
  "weight_sha256": "...",
  "weight_verified": true,
  "input_sha256": "...",
  "output_sha256": "...",
  "prediction": {},
  "confidence": 0.91,
  "latency_ms": 12.4,
  "load_latency_ms": 85.0,
  "device": "cpu",
  "cache_hit": false,
  "fallback_used": false,
  "error": null,
  "review_required": false,
  "attempts": []
}
```

推理失败返回 `status="error"`、空预测、空置信度和明确错误码；不会伪装成 `ok`。`needs_review` 仍保留可用预测，但明确标记需要人工或规则复核。

## 4. 单模型推理

```python
from matcurvs_patch.runtime import (
    ModelInferenceRequest,
    ModelRegistry,
    ModelServingRuntime,
    ModelSpec,
)

registry = ModelRegistry.from_manifest("deploy/model_assets.manifest.json")
serving = ModelServingRuntime(registry)
serving.register_adapter("my-model", adapter, spec=spec, config={})

result = serving.infer(
    ModelInferenceRequest(
        model_id="my-model",
        inputs=input_payload,
        task_id="task-001",
    )
)
```

首次推理为冷加载，`cache_hit=false`。同一适配器再次推理为热命中，`cache_hit=true`，`load_latency_ms=0.0`。调用 `serving.stats()` 可查看：

- 冷、热推理次数和延迟最小值、平均值、最大值；
- 冷加载延迟与失败次数；
- 状态分布、复核数量和 fallback 次数；
- 保留的 Trace 数量。

模型权重应通过 `spec.sha256` 和 `spec.expected_bytes` 提供。未声明 SHA-256 的目录型模型仍可运行，但结果会带 `weight_verified=false` 和 `weight_sha256_not_declared`，不能声称已做权重校验。

## 5. 独立仲裁

`EvidenceArbitrator` 不加载模型，也不依赖 XRD、曲线追踪或候选框逻辑。它只接收 `ModelInferenceResult`：

- 相同 `source_group` 的模型算同一证据来源；
- 未声明 `source_group` 但权重 SHA-256 相同的模型算同一证据来源；
- 同一来源只保留置信度最高的一条，不重复计票；
- 不同来源结果一致时，按独立来源置信度均值处理；
- 结果冲突时，需要达到独立来源数量和置信度加权占比要求；
- 达不到要求时返回 `needs_review=true`，不会用简单多数票盖过更强证据。

默认策略：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `min_confidence` | `0.55` | 多模型一致时的最低平均置信度 |
| `single_source_min_confidence` | `0.80` | 只有单一来源时可直接采用的最低置信度 |
| `min_independent_sources` | `2` | 冲突后形成共识所需的最少独立来源数 |
| `min_consensus_share` | `0.55` | 一组共识占全部来源置信度权重的最低比例 |

仲裁输出保留 `selected_result`、`confidence`、`model_evidence`、`conflicts`、`fallback_used`、`needs_review` 和 `consensus_share`。模型异常也会进入 `model_evidence` 和 `conflicts`，不会从证据列表消失。

## 6. 降级与复核

`infer_with_fallback()` 只在主模型返回 `error` 时尝试 fallback。主模型返回 `needs_review` 表示预测可用但不确定，不会被另一个模型静默替换。

fallback 行为：

1. 主模型失败原因写入 `fallback_reason` 和 `attempts[0].error`。
2. fallback 成功后，结果 `status` 改为 `degraded` 或 `needs_review`，`fallback_used=true`，`fallback_from` 记录主模型。
3. fallback 置信度按默认 `0.1` 比例下调，并保留 `raw_confidence` 与 `confidence_adjustment`，避免降级结果与主模型正常结果具有相同可信度。
4. 所有 fallback 都失败时返回 `error`，列出每次尝试，不保留猜测结果。

## 7. GPU 异常

设备字段以 `cuda` 开头时，推理前先检查：

- CUDA 不可用：返回 `gpu_unavailable`，不加载适配器；
- 当前进程 CUDA context 已污染：返回 `gpu_context_poisoned`，要求重启服务进程；
- 推理出现 `insufficient_vram` 或 CUDA OOM：返回 `gpu_insufficient_memory`，可重试或切换已登记的 CPU/轻量 fallback；
- 出现 `device-side assert`、`misaligned address`、`illegal memory access`：返回 `gpu_context_poisoned`，不继续复用该进程的 GPU context；
- 显存完整性失败：返回 `gpu_memory_integrity_failed`，不靠自动重试修复硬件问题。

推理服务不会假装清理损坏的 GPU 状态，也不会把 GPU 失败降级成与正常路径相同的置信度。

## 8. 边界

- Agent 和推理服务不包含训练入口，不接收学习率、优化器或训练轮次。
- 训练、数据构建和模型晋级由 `scripts/` 与 `matcurvs_patch/model_optimization/` 单独执行，结果通过模型清单发布。
- 推理超时由适配器或外部队列返回 `TimeoutError`，统一记录为 `model_timeout`。进程内线程无法被安全强制终止，服务不会在超时后把仍在运行的结果写成成功。
- Trace 默认保存在进程内，最多保留最近 512 条；需要长期保存时由调用方将 `trace_record()` 写入持久化存储。
- 本层不判断物相、价态、峰归属或科学结论，只管理模型运行契约、证据和降级记录。

## 9. 验证

专项测试覆盖注册表哈希校验、冷热缓存与 Trace、输出归一化、失败状态、GPU 预检、fallback 置信度调整、相关来源折叠、置信度加权仲裁和“无训练入口”约束：

```bash
python -m pytest -q agent/tests/test_stage6_model_serving.py
```

模型文件检查继续使用现有入口：

```bash
python scripts/verify_model_assets.py --profile full_demo --verify-hash --json
```
