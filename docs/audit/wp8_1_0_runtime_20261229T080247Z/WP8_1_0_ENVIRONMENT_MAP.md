# WP8.1.0 运行环境与依赖关系图

- 生成时间：`2026-12-29T08:02:47Z`
- 说明：本文件只记录只读盘点结果，不代表服务已启动或模型已验证。

## 1. 主机与仓库

| 项目 | 当前值 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.4 LTS |
| 架构 | Linux x86_64 |
| glibc | 2.35 |
| 仓库根目录 | `/root/autodl-tmp/mat-ai/projects/material-agent` |
| 分支 | `main` |
| HEAD | `f2dc0b77d924e49d132d635d701bba7d9723b3c2` |
| 进入本轮时工作区 | 55 个已跟踪修改、596 个未跟踪文件、0 个暂存文件 |
| 本轮前已有产物 | WP8.0 审计目录和历史验收报告均保留，不覆盖 |

## 2. 运行拓扑

```text
浏览器 / API Client
        |
        v
agent.api:app  (FastAPI 0.1.0)
  ├─ local profile   :8090
  ├─ public profile  :8091
  ├─ /health, /ready, /version, /studio
  └─ /v1/*  ──> Job Store / Artifact Store / Trace / Review
                     |
                     ├─ 4 个 Worker
                     │    cpu / model / vision / gpu
                     ├─ 7 个 MCP Server（HTTP 或 stdio）
                     │    literature, property, structure, materials-calc,
                     │    matcurvs, document, eln
                     ├─ llama-server（127.0.0.1:8080）
                     ├─ PaddleOCR Unix Socket
                     └─ Plottracer Unix Socket
```

当前所有 HTTP 服务、Worker 和服务栈管理的 MCP 均未运行。7 个 MCP stdio 进程仍在运行，但它们不监听端口，也不改变上述 API 服务未启动的状态。

## 3. Python 环境映射

| 用途 | 解释器 | Python | 环境类型 | 当前状态 |
| --- | --- | ---: | --- | --- |
| Agent / API / Worker / MCP | `/root/autodl-tmp/local-llama/venv/bin/python` | 3.12.4 | 外部共享 venv，`system-site-packages=true` | 可导入依赖；API 和 Worker 未启动 |
| PaddleOCR | `/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python` | 3.12.4 | 外部隔离 venv | 依赖存在；服务未启动 |
| Plottracer / RapidOCR | `/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python` | 3.14.10 | 外部隔离 venv | 依赖存在；服务未启动 |
| Agent CPU | 未发现项目内 `.venv` | 3.12.4（锁文件目标） | 无现成环境 | 只有 CPU 锁文件和 Bootstrap 方案 |

Agent CUDA 环境中 `mcp`、`torch`、`ase` 和 `sse-starlette` 的导入文件来自系统 Miniconda site-packages。当前有效版本与锁文件的关键差异是：

```text
sse-starlette: expected 3.0.2 / actual 3.7.1
```

本轮只读导入和依赖查询没有改变该环境。

## 4. 模型与权重映射

### 4.1 项目 `models` 软链接

```text
仓库路径：models
实际目标：/root/for_SICCAS/local-llama/models
```

该目标包含 Chat、视觉模型、MatCurvs 检测器和 MLIP 权重。它不包含两个 RAG 模型。

### 4.2 RAG 模型

```text
Qwen3-Embedding-0.6B
  config.json 绝对路径：/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
  model.safetensors：1,191,586,416 bytes

BGE Reranker v2-m3
  config.json 绝对路径：/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
  model.safetensors：2,271,071,852 bytes
```

索引位于 `data/semantic_index_qwen3_0.6b/`，包含 14,872 条向量，维度 1024。索引 metadata 记录的模型路径与 `config.json` 一致。

Manifest 的默认项目路径指向仓库 `models` 软链接下的同名目录，因此默认检查报告两个缺失；传入 `--external-models-dir /root/autodl-tmp/local-llama/models` 后检查通过。这是路径命名空间不一致，不是文件不存在。

### 4.3 MLIP 权重

```text
项目可见路径：models/mlip/mace-mp-0b3-medium.model
实际解析路径：/root/for_SICCAS/local-llama/models/mlip/mace-mp-0b3-medium.model
大小：79,472,952 bytes
SHA-256：2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012
```

MLIP 不在 Manifest 中，Agent CUDA 环境也没有 `mace-torch`。`MLIPService` 当前只能检测到候选文件并返回 `contract_verified`，没有完成模型加载或 Energy/Forces/Stress 推理。

## 5. 组件、入口和状态

| 组件 | 入口 / 路径 | 当前监听或状态 | 通过 `/ready` 所需条件 |
| --- | --- | --- | --- |
| FastAPI | `agent/api.py` → `agent.api:app` | 无进程 | API 进程存活 |
| API 启动器 | `scripts/run_api.py` | `--check` 通过 | 显式启动 local 或 public profile |
| Worker | `agent/worker.py`，参数 `--resource-class` | 4 类均无进程 | `cpu`、`model`、`vision`、`gpu` 均存活 |
| MCP 服务 | `deploy/mcp_registry.json`、`scripts/run_mcp_http.py` | 7 个 stdio 进程存活，HTTP 未启动 | 7 个 Streamable HTTP 服务均可访问 |
| llama-server | `config.json` 的 `llama-server` 配置 | 进程停止，`8080` 未监听 | 聊天探针可访问 |
| PaddleOCR | `scripts/calibrate_axis_ocr.py`，Unix Socket | Socket 存在但 `ConnectionRefused` | Socket 可连接 |
| Plottracer | `plottracer_bin`、RapidOCR Socket | Socket 存在但 `ConnectionRefused` | Socket 可连接 |
| GPU | `nvidia-smi` / `data/runtime/gpu_integrity.json` | RTX 3090，驱动 595.71.05；历史文件为 passed | `worker_vision` 可用且 GPU 状态非失败 |

当前 GPU 只读观察：RTX 3090，显存 24,576 MiB，当前使用约 1 MiB，空闲约 24,126 MiB。`data/runtime/gpu_integrity.json` 的检查时间为 `2026-12-23T08:55:29Z`，不是本轮重新测试结果。本轮没有执行显存分配、CUDA 推理或 GPU 压力测试。

## 6. 数据与配置路径

| 对象 | 路径 | 存在性 |
| --- | --- | --- |
| 文本索引 | `data/index.json` | 存在 |
| Job 数据库 | `data/jobs/agent_jobs.db` | 存在 |
| ELN 数据库 | `data/eln/materials_agent.db` | 存在 |
| Review 数据库 | `data/reviews/materials_review.db` | 存在 |
| 上传目录 | `data/uploads` | 存在 |
| 输出目录 | `data/outputs` | 存在 |
| Artifact 目录 | `data/artifacts` | 存在 |
| 语义索引 | `data/semantic_index_qwen3_0.6b/` | 存在 |
| 运行时安全配置 | `data/runtime/security.env` | 存在；未读取或输出密钥内容 |
| GPU 历史状态 | `data/runtime/gpu_integrity.json` | 存在；历史检查为 passed |

本轮没有打开数据库写入，没有修改数据文件、模型文件、索引或配置。

## 7. 环境与发布边界

以下结论来自只读检查，不能扩大解释：

- `agent.api:app` 入口存在，接口逻辑可被导入测试覆盖，但当前 CLI/API 服务不可用是因为服务未启动；
- 3 个现成 Python 环境存在，Agent CPU 环境不存在；没有执行环境重建；
- `sse-starlette` 当前实际版本与锁文件不一致；
- RAG 权重存在，配置路径可解析，Manifest 默认路径不能解析；没有做模型加载或检索质量评测；
- MLIP 权重存在，SHA-256 与计划一致；没有注册、加载、推理或物理一致性验收；
- GPU 当前可见，但本轮未做完整性复验；
- `release_ready=false`，正式 Release Manifest 不存在；
- 历史 MatCurvs Holdout 未解锁、未修改、未重跑。

## 8. 当前阻断关系

```text
本地服务栈未启动
  ├─ API :8090 / :8091 不可访问
  ├─ /ready 无法执行
  └─ Worker、MCP HTTP、llama、OCR、Plottracer 均不可用

模型路径不统一
  ├─ Manifest 默认路径指向仓库 models 软链接
  ├─ config.json 指向 /root/autodl-tmp/local-llama/models
  ├─ 项目 models 软链接指向 /root/for_SICCAS/local-llama/models
  └─ MLIP 未进入 Manifest / Registry

环境一致性
  └─ Agent CUDA 的 sse-starlette 3.7.1 与锁文件 3.0.2 不一致

发布门禁
  ├─ 干净环境重建未验证
  ├─ GPU 完整性未在本轮复验
  ├─ 独立人工真值 Holdout 未建立
  ├─ 正式 Release Manifest 不存在
  └─ 数据生产授权与真实回滚未完成
```

## 9. 下一阶段输入

本环境图支持以下后续工作，但不会自动执行：

1. **G1 / WP8.1.1**：在 API 不启动的前提下，梳理并设计只读 Research Workbench 聚合接口和现有 `/studio` 页面扩展；启动服务是另一项需要单独授权的操作。
2. **WP8.2.1**：统一 Manifest、`config.json`、软链接和 Registry/Serving 的资产引用规则；不复制权重，不擅自改软链接。
3. **WP8.4**：将 MLIP 作为独立可选能力，补齐登记、依赖、固定输入推理和物理一致性验收；不阻塞核心 Agent 工作流。
