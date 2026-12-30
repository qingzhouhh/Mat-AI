# Stage 20 WP6.6.3：GPU 与真实模型推理验收

- 状态：`verified`
- GPU 完整性：`true`
- 模型证据阻断：`WP6_5-BLK-010` / `verified_resolved`
- GPU 阻断：`WP6_5-BLK-013` / `verified_resolved`
- 发布就绪：`false`
- 本轮只做有界、低负载真实推理；不训练、不下载、不修改权重、不重启服务、不运行 Holdout。

## GPU 验收

| 检查 | 结果 |
| --- | --- |
| `gpu_detected` | `true` |
| `driver_verified` | `true` |
| `cuda_runtime_verified` | `true` |
| `pytorch_cuda_verified` | `true` |
| `tensor_compute_verified` | `true` |
| `numerical_consistency_verified` | `true` |
| `model_load_verified` | `true` |
| `model_inference_verified` | `true` |
| `repeated_inference_verified` | `true` |
| `memory_stability_verified` | `true` |

GPU 测试使用独立短生命周期子进程。测试进程结束后不保留显存占用，也没有停止或重启现有服务。

## 模型推理结果

- 登记模型：13
- 权重存在：11
- 完成真实推理并满足接口契约：10
- 可选模型缺失：2
- 失败模型：0
- 独立科学准确性已验证：`0`

| 模型资产 | 类别 | 加载 | 推理 | 输出契约 | 结论 |
| --- | --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `core` | `true` | `true` | `true` | `verified_inference` |
| `vision-qwen3-vl-4b` | `optional` | `true` | `true` | `true` | `verified_inference` |
| `vision-qwen2-5-vl-7b` | `optional` | `true` | `true` | `true` | `verified_inference` |
| `rag-qwen3-embedding-0-6b` | `optional_missing` | `false` | `false` | `false` | `optional_missing` |
| `rag-bge-reranker-v2-m3` | `optional_missing` | `false` | `false` | `false` | `optional_missing` |
| `matcurvs-axis-yolo` | `core` | `true` | `true` | `true` | `verified_inference` |
| `matcurvs-legend-yolo` | `core` | `true` | `true` | `true` | `verified_inference` |
| `project-foreground-hybrid` | `core` | `true` | `true` | `true` | `verified_inference` |
| `project-instance-router` | `core` | `true` | `true` | `true` | `verified_inference` |
| `evidence-fusion-ranker-v3` | `core` | `true` | `true` | `true` | `verified_inference` |
| `curve-connection-scorer-v1` | `core` | `true` | `true` | `true` | `verified_inference` |
| `band-gap-rf-model` | `optional` | `true` | `true` | `true` | `verified_inference` |
| `band-gap-rf-metadata` | `optional` | `true` | `false` | `true` | `metadata_verified` |

科学准确性没有在本次冒烟中被验证。一次固定输入推理成功只证明权重可以加载、执行并返回结构合格的输出，不等于模型在材料科学任务上的准确率通过验收。

## 外部组件

- PaddleOCR：通过本地 Unix socket 执行真实 OCR 推理。
- Plottracer：通过本地 Unix socket 执行真实曲线追踪并解析 CSV 与 metadata。
- MLIP：当前没有真实权重，保持 `requires_live_model`，不生成虚构能量、力或应力。

## 能力汇总

- 能力条目：15
- 真实推理已验证：12
- 可选且缺失：2
- 需要真实模型：1

## 发布边界

- 本轮完成的是运行与推理能力证据，不构成许可证、科学准确性或正式发布批准。
- 模型资产仍保留原许可证与发布治理结论；没有资产因推理成功而自动变为 `release_eligible=true`。
- `release_ready` 继续保持 `false`。
- 下一步为 WP6.6.4 数据授权与科研证据边界审计；不会自动启动 WP7。

## 证据文件

- `docs/release/stage20/wp6_model_dependencies/wp6_6_3_gpu_acceptance.json`：`423983cc3254…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_3_gpu_probe_log.json`：`b05c970f05a4…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_3_model_asset_inference_fingerprints.json`：`dba2efbe34fd…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_3_inference_acceptance.json`：`422289c63d48…`
- `docs/release/stage20/wp6_model_dependencies/wp6_6_3_capability_matrix.json`：`98dcae737743…`
