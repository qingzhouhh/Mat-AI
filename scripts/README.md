# `scripts/` 说明

`scripts/` 里是启动、检查、模型校验、建索引、数据准备和安全检查脚本。平时不需要全部运行，按场景选择即可。

下面命令中的 `python` 指已安装项目依赖的解释器；按 README 创建 `.venv` 后，也可统一写成 `"$MATERIAL_AGENT_PYTHON"`。

## 1. 日常启动与调用

| 脚本 | 作用 | 常用命令 |
| --- | --- | --- |
| `local_stack.sh` | 启停 API、Worker、7 个 MCP Server、OCR、Plottracer 和 `llama-server` 监督器，并汇总运行诊断 | `./scripts/local_stack.sh start local`、`status`、`check-http`、`diagnose`、`stop` |
| `llama_server_manager.py` | 解析模型配置、检查健康状态、启动 `llama-server` 并在异常退出后有限次重启 | `python scripts/llama_server_manager.py inspect --json`；通常由 `local_stack.sh` 调用 |
| `runtime_diagnostic_report.py` | 汇总 API、模型、Worker、GPU、MCP、隧道、Job、队列与最近工具指标 | `python scripts/runtime_diagnostic_report.py --json` |
| `lib_runtime_python.sh` | 供启动脚本读取 Python 路径，不直接运行 | 由 `local_stack.sh` 和 `share_studio.sh` 使用 |
| `demo_cli.py` | 命令行调用完整 Agent，支持文本、图片和 PDF | `python scripts/demo_cli.py --help` |
| `generate_codex_mcp_config.py` | 生成项目级 `.codex/config.toml` | `python scripts/generate_codex_mcp_config.py --host 127.0.0.1 --no-auth --output .codex/config.toml` |
| `init_api_key.py` | 为 `api`/`dual` 模式生成本地 API Key | `python scripts/init_api_key.py` |
| `run_api.py` | 用 `local` 或 `public` 配置启动 HTTP 服务；两种入口共用同一应用和启动流程 | 通常由 `local_stack.sh` 调用 |
| `run_mcp_http.py` | 启动单个 MCP Streamable HTTP 服务 | 通常由 `local_stack.sh` 调用 |
| `run_public_api.py` | `run_api.py --profile public` 的兼容包装，保留已有部署命令 | 新部署优先使用 `run_api.py` 或 `local_stack.sh` |
| `check_api_consistency.py` | 检查本地和公开入口的源码、配置、OpenAPI、网页资源和错误格式是否一致 | `python scripts/check_api_consistency.py --summary` |
| `share_studio.sh` / `tunnelmole_daemon.py` | 创建和回收临时公网地址 | `./scripts/share_studio.sh share`；临时域名会变化 |

## 2. 模型与验收

| 脚本 | 作用 | 示例 |
| --- | --- | --- |
| `verify_model_assets.py` | 按 manifest 检查路径、大小和 SHA-256 | `python scripts/verify_model_assets.py --profile full_demo --verify-hash --json` |
| `download_model_assets.py` | 按 manifest 固定版本下载公开上游模型或项目模型，支持 `chat`、`project_models`、`full_demo`、`rag`、`all` | `python scripts/download_model_assets.py --profile project_models --json` |
| `self_test.py` | 克隆后可运行的快速检查；默认允许模型缺失，并检查降级结果 | `python scripts/self_test.py` |
| `check_mcp_stack.py` | 初始化 7 个 MCP Server 并确认 41 个工具 | `python scripts/check_mcp_stack.py --host 127.0.0.1` |
| `check_agent_readiness.py` | 完整环境检查；缺少索引、RAG、视觉模型或模型服务时列出缺失项 | `python scripts/check_agent_readiness.py` |
| `verify_single_host_runtime.py` | 检查单机 REST、Worker、重试、注册表和失败回退 | `python scripts/verify_single_host_runtime.py` |
| `mcp_client_demo.py` | MCP 客户端连接示例 | `python scripts/mcp_client_demo.py --help` |
| `mcp_reliability_demo.py` | 验证 MCP 失败与恢复场景 | `python scripts/mcp_reliability_demo.py --help` |

## 3. GPU 完整性

```text
check_gpu_memory_integrity.py
check_gpu_full_vram.py
```

前者做轻量读写回环检查，后者可指定容量、分块和轮次做完整显存探测。两者只能说明当前节点在当前条件下的读写结果；失败时应停止 GPU 视觉服务、使用 CPU 降级或更换节点。

## 4. 常驻 OCR 与 Plottracer

```text
ocr_calibration_service.py
calibrate_axis_ocr.py
rapid_ocr_json.py
plottracer_service.py
```

这些脚本由 `local_stack.sh` 管理，避免每个请求重复启动 Python 和加载模型。缺少隔离环境或服务 socket 时，相关视觉能力会标记为降级。

## 5. 本地文献与索引

```text
pdf_to_text.py
extract_knowledge.py
build_index.py
build_semantic_index.py
prepare_local_papers.py
```

保留页码和引用关系的推荐链路：

```bash
python scripts/pdf_to_text.py
python scripts/extract_knowledge.py --rule-only
python scripts/build_index.py
python scripts/build_semantic_index.py   # 已安装并配置 embedding 模型时执行
```

`prepare_local_papers.py` 是“PDF 直接转 Markdown 全文”的轻量入口，不生成问答条目；同一批 PDF 不得同时经该入口与上面的三阶段链路写入同一索引。

## 6. 数据准备、评测与训练

以下脚本用于构建评测集、训练候选模型或核对回归结果，普通使用不需要运行：

```text
analyze_extraction_failures.py
build_document_batch_manifest.py
ingest_document_batch.py
mine_mn_pseudolabels.py
build_instance_dataset.py
build_instance_review_queue.py
build_union_dataset.py
evaluate_instance_checkpoint.py
train_instance_aux.py
train_l1_foreground.py
train_l1_embedding.py
train_candidate_router.py
train_bandgap.py
select_training_data.py
evaluate_agent_hybrid_hold90.py
run_matcurvs_rule_ablation.py
```

这些脚本依赖本地数据和 checkpoint，这些目录不随 Git 提供。指标和结果说明见 [MatCurvs 模块说明](../matcurvs_patch/README.md) 和 [适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 7. 安全检查与维护

```bash
python scripts/release_security_check.py
python scripts/scan_secrets.py README.md agent mcp_servers matcurvs_patch scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
python scripts/maintenance_cleanup.py --dry-run
```

`maintenance_cleanup.py` 应先运行 dry-run，确认待清理范围后再执行。
