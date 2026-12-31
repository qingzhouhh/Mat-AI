# Mat-AI 常用命令手册

本文列出日常最常用的启动、状态检查、API 调用、模型校验、MCP、测试、维护和清缓存命令，全部在仓库根目录执行。

> 文中命令以当前部署为例；换机器时只需替换 `ROOT` 和 `BASE`。不要在文档、脚本或聊天记录里写入真实 API Key。

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent

export ROOT="$PWD"
export PY="$(cat data/runtime/python.path 2>/dev/null || command -v python3)"
export BASE=http://127.0.0.1:8090     # 本机 local 入口
export USER_ID=web-chat-user
```

说明：

- `PY` 是项目运行时解释器。新环境可改为 `export PY=/path/to/venv/bin/python`。
- 本机 `8090` 在 `local`/`dual` 模式下免鉴权，用 `X-User-Id` 区分用户。
- 需要访问鉴权入口（`api` 模式，或 `dual` 的 `8091`）时，额外携带 `X-API-Key`；凭据在 `data/runtime/security.env`，不要提交到 Git。
- 下文默认在同一个 shell 中执行，`$BASE`、`$JOB_ID`、`$USER_ID` 不会跨终端保留。

---

## 1. 启动、停止、重启、状态

### 1.1 常用入口

`scripts/local_stack.sh` 是本地服务栈入口，模式：

| 模式 | 监听 | 说明 |
| --- | --- | --- |
| `local` | `127.0.0.1:8090` | 本机使用，免鉴权 |
| `api` | `127.0.0.1:8090` | 本机监听但要求 API Key |
| `dual` | `8090` + `8091` | `8090` 本机免鉴权，`8091` 对外鉴权入口 |

```bash
# 启动（默认 local）
./scripts/local_stack.sh start local

# 对外演示：本地 8090 + 鉴权 8091
./scripts/local_stack.sh start dual

# 查看状态（partial 时退出码可能非零，只是查看可加 || true）
./scripts/local_stack.sh status || true

# 一次诊断：API、模型、Worker、GPU、MCP、隧道、Job、工具耗时
./scripts/local_stack.sh diagnose

# 重启（改代码、改 config.json、改环境变量后）
./scripts/local_stack.sh restart local
./scripts/local_stack.sh restart dual

# 停止
./scripts/local_stack.sh stop
```

`local_stack.sh` 会管理：API、4 类 Worker、7 个 MCP Server、`llama-server`、OCR 服务、Plottracer 服务。`dual` 模式另起 8091 公网入口。

### 1.2 不经过服务栈，单独起 API

```bash
# 只校验运行 profile/环境，不起进程
"$PY" scripts/run_api.py --profile local --port 8090 --check

# 前台单独起一个 API
"$PY" scripts/run_api.py --profile local --host 127.0.0.1 --port 8090
"$PY" scripts/run_api.py --profile public --env-file data/runtime/security.env --host 127.0.0.1 --port 8091
```

### 1.3 服务栈状态与日志

```bash
cat data/runtime/stack.mode                       # 当前模式
bash scripts/local_stack.sh status || true        # 各进程 PID 与 ready 状态

# 日志
tail -f data/logs/agent-api.log
tail -f data/logs/agent-worker-model.log
tail -f data/logs/mcp-matcurvs.log
tail -f data/logs/llama-server.log
ls -lh data/logs
```

---

## 2. 页面入口与公网隧道

```text
Studio：       http://127.0.0.1:8090/studio
Chat：         http://127.0.0.1:8090/chat
运行台：       http://127.0.0.1:8090/demo
工具实验室：   http://127.0.0.1:8090/demo/tools
API 文档：     http://127.0.0.1:8090/docs
```

隧道（Tunnelmole）：

```bash
./scripts/share_studio.sh                 # 开启/复用隧道并打印公网地址
./scripts/share_studio.sh --base-only     # 只打印 base URL
./scripts/share_studio.sh resume          # 复用已有隧道
./scripts/share_studio.sh stop            # 关闭隧道

cat data/runtime/tunnel/public-url.txt    # 当前公网 base URL
tail -f data/logs/tunnelmole.log
```

隧道进程独立于 uvicorn：重启 API 不会改变公网 URL；`local_stack.sh stop` 会顺带关闭隧道。

---

## 3. 健康检查

```bash
curl -fsS "$BASE/health"   | python3 -m json.tool
curl -fsS "$BASE/ready"    | python3 -m json.tool
curl -fsS "$BASE/version"  | python3 -m json.tool
curl -fsS "$BASE/metrics"  | python3 -m json.tool
curl -fsS "$BASE/v1/operations" | python3 -m json.tool

# dual 模式：验证 8090 / 8091 是否来自同一代码与配置快照
"$PY" scripts/check_api_consistency.py --summary
"$PY" scripts/check_api_consistency.py \
  --local-url http://127.0.0.1:8090 --public-url http://127.0.0.1:8091 --summary

# MCP HTTP：初始化 7 个 Server，列出 44 个工具
"$PY" scripts/check_mcp_stack.py
./scripts/local_stack.sh check-http
./scripts/local_stack.sh check-stdio

# 本地路径、模型、llm 健康（直接输出 JSON）
"$PY" scripts/check_agent_readiness.py

# GPU 显存完整性探针
"$PY" scripts/check_gpu_memory_integrity.py --json
```

---

## 4. REST API 常用调用

### 4.1 提交对话任务

```bash
curl -fsS -X POST "$BASE/v1/chat" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"message":"解析 LiFePO4 的组成和元素质量分数","answer_mode":"auto"}'
```

带附件/图片/PDF 时把文件上传到 `data/uploads/<user>/`，或先调 `POST /v1/uploads`，然后：

```bash
curl -fsS -X POST "$BASE/v1/chat" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"message":"分析这份图谱","attachment_path":"data/uploads/web-chat-user/a.png","answer_mode":"auto"}'
```

批量对话/论文批处理入口：`POST /v1/chat/batch`、`POST /v1/papers/batch`。

### 4.2 取任务、看结果、看证据

```bash
# 最近更新的任务（按 updated_at 倒序；jobs[0] 是最近更新，不一定是最新创建）
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs?limit=10" | python3 -m json.tool

# 查看并导出最近一条任务 ID 到当前 shell
export JOB_ID=$(curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs?limit=1" |
  python3 -c 'import json,sys; j=json.load(sys.stdin).get("jobs",[]); print(j[0]["job_id"] if j else "")')
echo "$JOB_ID"

# 任务状态
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID" | python3 -m json.tool

# 最终结果（大数组在 artifact 里）
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/result" | python3 -m json.tool

# 研究工作台聚合证据：job/result/events/artifacts/traces/reviews/aggregation
curl -fsS -H "X-User-Id: $USER_ID" \
  "$BASE/v1/jobs/$JOB_ID/workbench?event_limit=50&artifact_limit=50&trace_limit=20&review_limit=50" |
  python3 -m json.tool

# SSE 实时事件（断线可用 after_event_id 续传；Ctrl-C 退出）
curl -N -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/events"
curl -N -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/events?after_event_id=10"

# 取消任务
curl -fsS -X POST -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/cancel" | python3 -m json.tool
```

### 4.3 直接调用单个工具

工具名和参数来自 `GET /v1/mcp/registry` 的 `tools[].name` / `example_args`：

```bash
curl -fsS -X POST "$BASE/v1/tools/run" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"tool_name":"parse_composition","arguments":{"formula":"LiFePO4"}}' |
  python3 -m json.tool

curl -fsS -X POST "$BASE/v1/tools/run" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"tool_name":"search_literature","arguments":{"query":"XRD Rietveld 差谱 Rwp","top_k":3}}' |
  python3 -m json.tool
```

高风险/写操作工具必须显式确认才会创建 Job，否则返回 `409 confirmation_required`：

```bash
curl -fsS -X POST "$BASE/v1/tools/run" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"tool_name":"record_experiment","arguments":{"record":{"title":"LiFePO4 烧结实验","sample_id":"S-001","formula":"LiFePO4","temperature_c":700,"duration_min":120}},"confirmed":true}'
```

### 4.4 Trace、复核、Memory

```bash
# 按 trace_id 查调用证据
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/traces/$TRACE_ID" | python3 -m json.tool

# 人工复核队列
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/reviews?status=pending&limit=20" | python3 -m json.tool
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/reviews?job_id=$JOB_ID" | python3 -m json.tool

# 复核结论：accept / reject / request_changes
curl -fsS -X POST "$BASE/v1/reviews/$REVIEW_ID/decision" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: $USER_ID" \
  -d '{"decision":"accept","notes":"人工核对通过"}'

# Memory 默认关闭；启用后（见第 10 节环境变量）：
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/memory/status" | python3 -m json.tool
curl -fsS -H "X-User-Id: $USER_ID" "$BASE/v1/memory/review-queue?limit=20" | python3 -m json.tool
```

### 4.5 MCP 注册表

```bash
curl -fsS "$BASE/v1/mcp/registry" |
  python3 -c 'import json,sys; d=json.load(sys.stdin); print(len(d["servers"]), sum(len(s["tools"]) for s in d["servers"]))'
# 期望输出：7 44
```

---

## 5. CLI 与脚本式调用

```bash
# 进程内单次问答（不经过 Job/Worker）
"$PY" scripts/demo_cli.py --question "解析 LiFePO4 的组成和质量分数" --json

# 带图片
"$PY" scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性。" \
  --image examples/sample_data/02_xrd_pattern.png --answer-mode auto --json

# 不依赖 Ollama 的自测（模型缺失时验证降级边界）
"$PY" scripts/self_test.py
"$PY" scripts/self_test.py --require-models
```

---

## 6. 模型资产：下载与校验

```bash
# 只看计划，不下载
"$PY" scripts/download_model_assets.py --profile project_models --dry-run

# 下载项目模型 / 完整演示资产
"$PY" scripts/download_model_assets.py --profile project_models --json
"$PY" scripts/download_model_assets.py --profile full_demo --json

# 校验存在性、大小和 SHA-256（不加载权重）
"$PY" scripts/verify_model_assets.py --profile full_demo --verify-hash --json
"$PY" scripts/verify_model_assets.py --profile all --verify-hash --json

# models/ 是指向外部盘的软链接时
"$PY" scripts/verify_model_assets.py --profile full_demo --verify-hash \
  --external-models-dir /path/to/real/models --json
```

Profile：`chat`、`project_models`、`full_demo`、`rag`、`all`。模型清单在 `deploy/model_assets.manifest.json`。

---

## 7. 测试与代码质量检查

```bash
# 定向测试
"$PY" -m pytest -q agent/tests/test_wp8_workbench_frontend.py

# 全量测试
"$PY" -m pytest -q agent/tests

# 语法与格式
"$PY" -m compileall -q agent mcp_servers matcurvs_patch
node --check web/assets/mat-ai-workbench.js
git diff --check

# 凭据/密钥扫描（不打印值）
"$PY" scripts/scan_secrets.py --fail-on-findings
```

---

## 8. 日常维护

### 8.1 查看磁盘占用

```bash
du -sh data/* 2>/dev/null | sort -h | tail -15
du -sh data/matcurvs_outputs data/artifacts data/outputs data/cache 2>/dev/null
```

### 8.2 安全清理（先 dry-run，再 `--apply`）

```bash
# 只查看计划
"$PY" scripts/maintenance_cleanup.py \
  --matcurvs-output-days 7 \
  --job-result-days 7 \
  --include-eval-cache

# 确认后再删
"$PY" scripts/maintenance_cleanup.py \
  --matcurvs-output-days 7 \
  --job-result-days 7 \
  --include-eval-cache \
  --apply
```

脚本不会动上传文件、已注册 artifact、解析文档、ELN 数据库、训练 checkpoint 和实验报告。`--artifact-days` 必须同时带 `--allow-artifact-delete`，默认不动 artifact。

### 8.3 只读查看数据库

```bash
sqlite3 -readonly data/jobs/agent_jobs.db \
  "SELECT status, COUNT(*) FROM jobs GROUP BY status ORDER BY 2 DESC;"

sqlite3 -readonly data/reviews/materials_review.db \
  "SELECT status, COUNT(*) FROM reviews GROUP BY status;"

# 最近 10 条任务
sqlite3 -readonly data/jobs/agent_jobs.db \
  "SELECT job_id, user_id, operation, status, updated_at FROM jobs ORDER BY updated_at DESC LIMIT 10;"
```

### 8.4 重建本地文献索引

更新 `data/literature/` 后：

```bash
"$PY" scripts/build_index.py             # BM25：data/index.json
"$PY" scripts/build_semantic_index.py    # Dense：data/semantic_index_qwen3_0.6b
./scripts/local_stack.sh restart local   # 让服务重新加载
```

### 8.5 代码状态（只检查，不自动提交）

```bash
git status --short
git diff --stat
git log --oneline -5
```

---

## 9. 清缓存

### 9.1 先判断是否命中缓存

- MatCurvs 结果字段：`trajectory_cache_hit: true`、`semantic_context.cache_hit`、`calibration.cache_hit`、`curve_count_source: vision_model_cached`
- Agent 回答：`result.cache.hit: true`、`ttl_seconds: 600`
- 在线 Materials Project：`provenance.cache_hit`，来源 `materials_project_rest_v2`
- 服务暖机（模型已加载、BM25 索引常驻、llama-server 前缀缓存）不是结果缓存，但同样是“第二次更快”的原因

### 9.2 清 MatCurvs 磁盘缓存（立即生效，无需重启）

```bash
rm -f data/matcurvs_outputs/trajectory_cache/* 2>/dev/null
rm -f data/matcurvs_outputs/semantic_cache.json \
      data/matcurvs_outputs/calibration_cache.json \
      data/matcurvs_outputs/curve_count_cache.json
rm -f data/matcurvs_qwen25_counts.csv        # 旧 VLM 曲线数 CSV 缓存，可选
```

### 9.3 清进程内缓存（回答缓存、MP 缓存、索引与模型加载）

```bash
./scripts/local_stack.sh restart local
```

重启后首个请求会变慢（模型和索引重新加载），属于正常现象。

### 9.4 不改配置、等自然过期

- Agent `ResponseCache` 与 MP 内存缓存：600 秒 TTL（只对无上下文的静态回答生效）
- 想关闭缓存：`agent.response_cache.enabled=false`（需重启），或设置 `MATERIAL_AGENT_RESPONSE_CACHE_ENABLED=false`
- 关闭 MP 缓存：`MATERIALS_PROJECT_CACHE_TTL_SECONDS=0`

### 9.5 不要误删

| 路径 | 说明 |
| --- | --- |
| `data/cache/paddlex` | OCR 模型缓存，删了要重新下载/初始化 |
| `data/matcurvs_outputs/<hash>_plottracer/` | 历史任务输出，不是缓存 |
| `data/artifacts`、`data/outputs`、`data/runtime/job-results` | 任务产物与结果 |
| `data/jobs/agent_jobs.db`、`data/reviews/materials_review.db`、`data/eln/materials_agent.db` | 持久化数据库 |
| `data/index.json`、`data/semantic_index_qwen3_0.6b` | 检索索引 |
| `data/eval_cache_*`、`data/debug_cache_*` | 评测/调试遗留，确认没有评测在跑时可删 |

---

## 10. 常用环境变量

| 变量 | 作用 |
| --- | --- |
| `MATERIAL_AGENT_PYTHON` | 脚本和子进程使用的 Python |
| `MATERIAL_AGENT_TOOL_TRANSPORT` | MCP 传输：`auto` / `mcp_http` / `inprocess` |
| `MATERIAL_AGENT_RESPONSE_CACHE_ENABLED` | 开关 Agent 回答缓存 |
| `MATERIALS_PROJECT_CACHE_TTL_SECONDS` | MP 在线 API 内存缓存 TTL，0 关闭 |
| `MATERIALS_PROJECT_API_KEY` | 在线 Materials Project API Key |
| `MATERIALS_DATA_ACCESS_MODE` | 本地 MP/JARVIS/Starrydata2 查询模式；默认 `production`，隔离本地审计用 `local_audit` |
| `MATERIAL_AGENT_MEMORY_ENABLED` / `MATERIAL_AGENT_MEMORY_DB_PATH` | 开启 Agent Memory（默认关闭，需同时给独立 SQLite 路径） |
| `MATCURVS_CACHE_ROOT` | 指定 MatCurvs 缓存目录；评测时指向空目录实现冷缓存隔离 |
| `MATERIAL_AGENT_API_KEY` / `MATERIAL_AGENT_API_KEYS_JSON` | `api`/`public` 入口鉴权凭据（不要写入仓库） |

---

## 11. 常见问题速查

```bash
# curl 报 URL using bad/illegal format：检查变量是否为空、占位符是否替换
echo "$BASE" "$USER_ID" "$JOB_ID"

# status 返回非零但进程都在：可能只是 partial（缺少可选模型），用 diagnose 看细节
./scripts/local_stack.sh status || true
./scripts/local_stack.sh diagnose

# dual 报 api-consistency mismatch：重启同一模式，确保 8090/8091 跑同一快照
./scripts/local_stack.sh restart dual

# 端口占用（有 ss 用 ss -ltnp，有 lsof 用 lsof -i -P -n）
netstat -ltnp 2>/dev/null | rg ':(8080|8090|8091|8103|8104|8105|8106|8107|8108|8109)\b'

# 某个进程没起来先看对应日志
tail -n 100 data/logs/agent-api.log
tail -n 100 data/logs/agent-worker-model.log
tail -n 100 data/logs/llama-server.log
```
