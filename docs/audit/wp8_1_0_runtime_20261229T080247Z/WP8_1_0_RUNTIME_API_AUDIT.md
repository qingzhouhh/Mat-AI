# WP8.1.0 Runtime / API 只读审计

- 审计时间：`2026-12-29T08:02:47Z`
- 计划来源：`mat-ai-change-codex-wp8-wp12.md`
- 阶段状态：`verified_read_only_audit`
- WP8.1.0：已完成；WP8.1 与 WP8：未完成
- 发布状态：`release_ready=false`
- 本轮授权边界：用户本次要求核对并实施计划，仅视为 G0 对 WP8.1.0 只读审计的确认，不代表 G1 已批准，也不授权修改环境、配置、软链接或服务。

## 1. 结论

Agent API 当前没有运行。直接原因是本地服务栈整体处于停止状态，而不是 FastAPI 入口、Python 解释器或运行依赖缺失。

当前稳定事实如下：

- FastAPI 入口是 `agent/api.py` 中的 `agent.api:app`，版本为 `0.1.0`。
- `local` 与 `public` 两个 profile 共用同一份 `agent.api:app`，由 `scripts/run_api.py --profile local|public --port <port>` 启动。
- `scripts/run_api.py --check` 对两个 profile 均通过；`data/runtime/security.env` 存在，`public` profile 的鉴权配置可用。该检查只验证环境，不代表 API 已运行。
- `data/runtime/stack.mode` 为 `dual`；按当前配置，本地 API 端口为 `8090`，公开 API 端口为 `8091`。
- `scripts/local_stack.sh status` 显示 API、Worker、llama-server、MCP HTTP、PaddleOCR 和 Plottracer 均为 stopped；`8090`、`8091` 和其他相关端口均无监听。
- 即使只启动 API 进程，`/ready` 仍不会返回 ready。当前 Worker、MCP HTTP、聊天模型、PaddleOCR 和 Plottracer 均未运行，两个 Unix Socket 文件存在但连接被拒绝。
- 当前有 7 个 stdio 形态的 MCP 进程存活，使用 Agent CUDA Python 环境；它们不监听 HTTP 端口，不能满足 `/ready` 中的 MCP HTTP 检查。
- 工作区在进入本轮前已有 55 个已跟踪修改文件和 596 个未跟踪文件，暂存区为空。本轮只新增审计文件，没有修改业务代码、配置、环境、模型或数据。

## 2. API 入口与端点

| 项目 | 当前实现 |
| --- | --- |
| ASGI 应用 | `agent/api.py` → `agent.api:app` |
| 应用版本 | `0.1.0` |
| 启动器 | `scripts/run_api.py --profile local|public --port <port>` |
| 默认本地 API 端口 | `8090` |
| 默认公开 API 端口 | `8091` |
| 环境文件 | `data/runtime/security.env`，存在；未读取或记录密文内容 |
| 进程管理 | `scripts/local_stack.sh`；双模式声明为 `dual` |
| 业务 API 共用 | `local` 与 `public` 共用同一路由、请求模型和错误协议；入口差异仅在启动、鉴权和运行时边界 |

已确认的主要端点：

| 端点 | 用途 | 当前可达性 |
| --- | --- | --- |
| `/health` | 进程级存活检查，返回 `{"status":"ok"}` | 不可达，API 未运行 |
| `/ready` | 最小就绪报告 | 不可达，API 未运行 |
| `/version` | 应用版本、契约指纹和配置的检索路径 | 不可达，API 未运行 |
| `/v1/diagnostics/readiness` | 鉴权后的详细就绪信息 | 不可达，API 未运行 |
| `/v1/*` | Job、工具、Review、Artifact 等业务接口 | 不可达，API 未运行 |
| `/studio` 与静态资源 | Research Studio 页面壳 | 不可达，API 未运行 |

`/version` 中的检索算法字段只表示配置声明的路径，不表示模型已经加载。实际 dense 与 reranker 状态由每次 `search_literature` 的返回元数据给出。

## 3. 当前运行状态

### 3.1 进程与端口

| 对象 | 当前状态 |
| --- | --- |
| `agent-api` / `agent-api-public` | 已停止，PID 文件陈旧 |
| `agent-worker-cpu/model/vision/gpu` | 全部已停止 |
| `llama-server` | 已停止，`8080` 未监听 |
| `mcp-*`（由服务栈管理的 HTTP 进程） | 全部已停止 |
| MCP stdio 进程 | 7 个存活，均为 `mcp_servers.*` |
| PaddleOCR 服务 | 已停止，`data/runtime/ocr-paddle.sock` 连接被拒绝 |
| Plottracer 服务 | 已停止，`data/runtime/plottracer.sock` 连接被拒绝 |
| TCP 检查 | `8080`、`8090`、`8091`、`8103–8109`、`11434` 均未监听 |

`scripts/local_stack.sh status` 的只读结果：

```text
deployment-mode      dual
agent-api            stopped
agent-api-public     stopped
agent-worker-*       stopped
llama-server         stopped
mcp-*                stopped
ocr-paddle           stopped
plottracer           stopped
agent-readiness      unreachable
public-api-readiness unreachable
api-consistency      mismatch (Connection refused)
```

### 3.2 `/ready` 的实际判定条件

`/ready` 由 `agent/api.py` 的 `_build_readiness_report()` 生成，不是简单的进程存活检查。它要求：

- 核心目录和文件存在：检索索引、Job 目录、ELN 目录、上传目录、输出目录、Artifact 目录；
- 3 个 MatCurvs checkpoint 文件存在：foreground、axis、legend；
- 4 个 Worker 全部存活：`cpu`、`model`、`vision`、`gpu`；
- 7 个 MCP Server 均可通过 Streamable HTTP 访问并完成工具列表查询；
- PaddleOCR 与 Plottracer Unix Socket 可连接；
- 聊天模型可访问；
- 视觉模型文件存在、`worker_vision` 存活，且 GPU 完整性文件没有处于失败状态。

当前文件类检查均存在，但运行类检查不满足。因此：

- API 不可用的直接原因：API 进程未启动；
- 如果只启动 API，`/ready` 仍为 `false` 的原因：Worker、MCP HTTP、聊天模型、PaddleOCR、Plottracer 均未运行；`worker_vision` 也不存在，视觉能力不可用。

`data/runtime/gpu_integrity.json` 保存的是 `2026-12-23T08:55:29Z` 的历史检查结果，状态为 `passed`。本轮只读取该文件，没有执行 GPU 推理、显存分配、压力测试或完整性复验。

## 4. Python 运行环境

| Profile | 解释器 | Python | 包数量 | system-site-packages | 当前判断 |
| --- | --- | ---: | ---: | --- | --- |
| Agent CUDA 12.4 | `/root/autodl-tmp/local-llama/venv/bin/python` | 3.12.4 | 326 | `true` | 外部共享环境，可导入核心模块；闭包与锁文件有 1 项差异 |
| PaddleOCR | `/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python` | 3.12.4 | 72 | `false` | 外部隔离环境；PaddleOCR 3.8.0、PaddlePaddle 3.2.1、PaddleX 3.8.0 |
| Plottracer | `/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python` | 3.14.10 | 22 | `false` | 外部隔离环境；Plottracer 0.2.0、RapidOCR 3.9.2、ONNX Runtime 1.32.0 |
| Agent CPU | 项目内不存在 `.venv`；未创建 | 3.12.4（目标） | — | — | 只有 CPU 锁文件与 Bootstrap 计划，没有现成解释器 |

Agent CUDA 环境中当前实际生效的关键版本：

```text
fastapi==0.115.14
starlette==0.46.2
uvicorn==0.56.0
anyio==4.16.0
mcp==2.3.0
httpx==0.29.0
torch==2.5.1+cu124
transformers==4.57.6
ase==3.30.0
sse-starlette==3.7.1
```

Agent CUDA 启用了 `include-system-site-packages=true`。本轮导入检查显示 `mcp`、`torch`、`ase` 和 `sse-starlette` 实际来自外部 Miniconda 的 site-packages。锁文件要求 `sse-starlette==3.0.2`，实际为 `3.7.1`，因此不能宣称运行时闭包与锁文件完全一致。

项目内 `.venv`、`.venv-paddle`、`.venv-plottracer` 均不存在。运行依赖通过外部环境提供。

## 5. 依赖锁文件

| 锁文件 | 精确包条目 | SHA-256 数量 | 当前文件 SHA-256 | 主要结论 |
| --- | ---: | ---: | --- | --- |
| `deploy/requirements-agent-cu124.lock.txt` | 139 | 153 | `2d4f0d14fba8f327ef51eb1d05cae213cf7ed3519a6bd4c05fe32f81abd6c9d9` | 精确固定；含 CUDA 运行时依赖；`sse-starlette` 与当前共享环境不一致 |
| `deploy/requirements-agent-cpu.lock.txt` | 126 | 140 | `201d6ed636ad30de4d9e6ab7749e563b74a1779cdced2f766c538a35eaecd337` | 精确固定；无 CUDA 运行时 wheel 或 `triton`；`nvidia-ml-py` 是纯 Python NVML 客户端 |
| `deploy/requirements-paddle.lock.txt` | 72 | 88 | `5af6889742ebd49a8b2d6b717ba9dae9462d53a697cf80b56aa0f430c6cc013b` | 精确固定；与 PaddleOCR 环境匹配 |
| `deploy/requirements-plottracer.lock.txt` | 22 | 26 | `a6f1087d0df2e15565aae5196abc3f63d10dfa766c4e78ab53e74c0da26d8eab` | 精确固定；与 Plottracer 环境匹配 |

合计 359 个包条目、407 个 SHA-256。`scripts/bootstrap_runtime_env.py` 在安装路径中使用 `--require-hashes`，其 dry-run 行为已在历史 WP6.4.5 审计中核对；本轮没有创建环境、安装依赖或执行真实重建。

## 6. 运行边界与问题

| 编号 | 状态 | 说明 |
| --- | --- | --- |
| WP8.1.0-RT-01 | open | API、Worker、HTTP MCP、llama-server、OCR、Plottracer 全部未启动；当前 `agent-readiness` 和 `public-api-readiness` 均不可达 |
| WP8.1.0-RT-02 | open | 服务停止后遗留了多个 PID 文件和两个 Unix Socket 文件，Socket 已拒绝连接；本轮未清理，避免改变运行状态 |
| WP8.1.0-RT-03 | open | Agent CUDA 共享环境启用系统 site-packages，且 `sse-starlette` 实际 3.7.1、锁文件要求 3.0.2 |
| WP8.1.0-RT-04 | information | 7 个 stdio MCP 进程存在，但不是可被 API `/ready` 调用的 Streamable HTTP 服务 |
| WP8.1.0-RT-05 | blocked_by_gate | 启动服务栈会改变运行状态并可能占用 GPU、端口和 Socket，需要后续明确授权；本轮只读审计不启动或重启服务 |

## 7. 验证记录

- `scripts/run_api.py --profile local --port 8090 --check`：通过。
- `scripts/run_api.py --profile public --port 8090 --check`：通过，公开 profile 鉴权环境可用。
- `scripts/local_stack.sh status`：退出码 1；服务栈停止，readiness unreachable，API 一致性检查因连接被拒绝而不匹配。
- 端口和 Unix Socket 只读探测：目标 TCP 端口均关闭；两个组件 Socket 均连接被拒绝。
- 相关回归测试：`59 passed`，包含模型 Manifest、文献检索、运行时一致性、Research Readiness、下载模型资产、API 错误处理和 Stage 1 Runtime 测试；仅有 Starlette `BlockingPortal` 的弃用警告，无测试失败。
- 本轮未运行完整 pytest，未执行真实模型加载、网络下载、GPU 压测、Holdout 或生产 smoke test。

## 8. 阶段判断

WP8.1.0 要求的运行时、API 入口、依赖环境、端口与进程关系均已确认。Agent API 不可用的真实原因已定位到服务未启动；即使单独启动 API，也不能通过完整 `/ready` 检查。

下一步停在 **G1**。G1 需要人工确认两件独立的后续事项：

1. 是否批准进入 `WP8.1.1` 的 Research Workbench 设计与只读聚合接口梳理；
2. 是否另行授权受控的本地服务栈恢复与环境治理。服务恢复不等同于授予模型、数据、生产配置或 Git 操作权限。

本轮未修改环境、配置、软链接、模型、数据库、服务或历史验收报告；未执行 Git add、commit、push、merge、rebase、reset、checkout、clean、stash 或 tag。
