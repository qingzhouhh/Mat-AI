# `scripts/` 说明

`scripts/` 只保留运行、验收、数据索引、模型下载/校验和受保护运维任务实际使用的
入口，共 49 个脚本（不含本文件）。普通使用者不需要运行全部脚本。

## 1. 日常启动与调用

| 脚本 | 作用 | 示例 |
| --- | --- | --- |
| `local_stack.sh` | 启停 API、Worker、7 个 MCP、OCR/Plottracer | `./scripts/local_stack.sh start local`、`status`、`stop` |
| `lib_runtime_python.sh` | 被启动脚本 source 的解释器解析库，不直接执行 | 优先 `MATERIAL_AGENT_PYTHON`、`.venv`、已记录或正在运行的 Agent 解释器，最后检查系统 Python |
| `init_api_key.py` | 生成权限为 `0600` 的本地 API Key | `python scripts/init_api_key.py` |
| `run_mcp_http.py` | 启动单个白名单 Streamable HTTP MCP | 由 `local_stack.sh` 调用 |
| `run_public_api.py` | `dual` 模式下启动受鉴权的 8091 入口 | 由 `local_stack.sh` 调用 |
| `generate_codex_mcp_config.py` | 生成项目级 `.codex/config.toml` | `python scripts/generate_codex_mcp_config.py --host 127.0.0.1 --no-auth --output .codex/config.toml` |
| `demo_cli.py` | 用 CLI 验证文本、图片或 PDF 任务 | `python scripts/demo_cli.py --question "SiO2 的摩尔质量是多少？"` |
| `pdf_chart_workflow_demo.py` | 验证 PDF Figure、曲线和 Artifact 链路 | `python scripts/pdf_chart_workflow_demo.py --help` |
| `self_test.py` | clone-safe 冒烟检查；默认验证模型缺失时的 `not_trained` 边界，完整环境可强制要求模型 | `python scripts/self_test.py`、`python scripts/self_test.py --require-models` |
| `download_model_assets.py` | 按 manifest 下载公开上游模型或项目 `tar.gz` 模型包，支持预演、路径保护与 SHA-256 校验；外部 `models/` 软链接使用 `--external-models-dir` | `python scripts/download_model_assets.py --profile full_demo --dry-run --json` |
| `upload_model_assets.py` | 校验并按 manifest 打包私有发布资产为确定性 `tar.gz`；显式 `--execute` 时以单 commit 上传 | `python scripts/upload_model_assets.py --dry-run --json` |
| `share_studio.sh` / `tunnelmole_daemon.py` | 创建和回收临时公网分享地址 | `./scripts/share_studio.sh share`；地址不是永久域名 |

## 2. 验收、安全与发布

```text
check_agent_readiness.py
check_mcp_stack.py
check_gpu_memory_integrity.py
check_gpu_full_vram.py
verify_model_assets.py
download_model_assets.py
upload_model_assets.py
verify_single_host_runtime.py
mcp_client_demo.py
mcp_reliability_demo.py
release_security_check.py
scan_secrets.py
maintenance_cleanup.py
```

- `check_mcp_stack.py`：逐个初始化 7 个 MCP Server，确认 41 个工具可列出。
- `check_agent_readiness.py`：严格完整环境检查，要求本地索引、RAG 模型、视觉模型和对话服务都存在；只做最小/降级部署时使用 `self_test.py` 与 `check_mcp_stack.py`。
- `check_gpu_*`：检查 GPU 显存分配与读写完整性。
- `verify_single_host_runtime.py`：验证单机 REST、Worker、重试、注册表和降级路径。
- `verify_model_assets.py`：按 `deploy/model_assets.manifest.json` 检查路径、大小和 SHA-256，不加载权重。
- `download_model_assets.py`：公开模型从固定上游 revision 获取；项目模型包只下载一次，核对 `SHA256SUMS`，安全解压并逐文件校验大小与 SHA-256 后安装。也支持通过 `--local-release-archive` 安装本地项目资产。
- `upload_model_assets.py`：只选择 manifest 中由 `bundle.members_from_source_kinds` 和显式开关批准的私有成员，当前为 8 个文件，并打包为 `bundle/Mat-AI-model-assets-v2.tar.gz`；包含 foreground、instance router、两个 JSON 线性模型、band-gap 模型及元数据，以及仅在 `include_unverified_upstream_weights=true` 时纳入的 Axis/Legend。公开 Qwen/BGE 模型不打包。Axis/Legend 的许可证仍为 `UNVERIFIED`，只能随私有仓库分发。默认预演，`--bundle-output` 可只生成本地包，`--execute` 才上传，并拒绝把下载镜像当作上传端点。
- `release_security_check.py`、`scan_secrets.py`：检查 Git 发布边界与疑似密钥，不打印真实值。
- `maintenance_cleanup.py`：清理过期运行产物；执行前使用 dry-run。

## 3. 常驻 OCR 与 Plottracer

```text
ocr_calibration_service.py
plottracer_service.py
rapid_ocr_json.py
calibrate_axis_ocr.py
```

这四个脚本由 `local_stack.sh` 管理，避免每个请求重复加载 OCR/轨迹模型。缺少隔离
Python 环境或外部校验时，相关视觉能力应明确降级。

## 4. 本地文献与索引

```text
pdf_to_text.py
extract_knowledge.py
build_index.py
build_semantic_index.py
prepare_local_papers.py
```

推荐的可追溯问答链路（保留页码和引用）：

```bash
python scripts/pdf_to_text.py
python scripts/extract_knowledge.py --rule-only
python scripts/build_index.py
python scripts/build_semantic_index.py   # 仅在部署 dense embedding 模型后；默认读取 config.json 的 retrieval.embedding_model
```

`prepare_local_papers.py` 是“PDF 直接转 Markdown 全文”的轻量兼容入口，不生成问答条目：

```bash
python scripts/prepare_local_papers.py --input-dir data/papers \
  --output-dir data/literature/papers
python scripts/build_index.py
```

不要把同批 PDF 同时跑两条链路再一起入索引，否则相同正文会产生重复片段。两条
链路都默认读取被忽略的 `data/papers/`，需要真实论文时先由使用者自行放入。

索引和原始论文位于被忽略的 `data/`，不会进入 Git。dense/reranker 不可用时，
检索必须显示 `bm25_only`。

## 5. 文档批处理与受保护模型任务

以下脚本服务于 API/Worker 的受保护运维任务或模型评测，普通聊天和图谱分析不需要
手动运行：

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
```

这些入口依赖本地数据集和 checkpoint，默认数据目录被 `.gitignore` 排除，且不应对
匿名公网用户开放。实验性负结果模块及其专项评测脚本不随公开仓库分发，结论汇总在
README 和 `docs/MATCURVS_PATCH_AND_OPTIMIZATION_CN.md`。

## 6. 回归门禁

`evaluate_agent_hybrid_hold90.py` 与 `run_matcurvs_rule_ablation.py` 被仓库测试
直接加载，用于验证自动 K、缓存命名空间、规则是否真正触发以及消融口径。它们需要
本地评测数据，公开源码仓库只保留测试契约。
