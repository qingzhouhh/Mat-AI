# Mat-AI 批量处理、并发、队列与硬件容量说明

更新时间：2026-12-17

本文说明当前已经实现的批量处理能力、并发边界、任务队列、重试和降级策略，以及在什么硬件条件下能跑多大的批量任务。凡是“建议容量”，都需要用本文给出的压测矩阵在本机或目标服务器验证，不能把建议值当成保证值。

## 一、先说结论

当前是**单机异步批处理架构**，不是一次性把整批文件同时塞进 GPU：

- REST API 接收任务，SQLite 保存任务、状态、事件和租约；
- 4 个独立资源 worker 消费任务：`cpu`、`model`、`vision`、`gpu`；
- 每个 worker 进程一次领取一个任务，不同资源类可以并行；
- 一个批处理任务中的多个文件默认**逐项顺序执行**；
- 同一个用户最多同时保留 4 个活动任务（默认值，可配置），超过返回 HTTP 429；
- `/v1/chat/batch` 和 `/v1/papers/batch` 单批最多 20 个文件；
- ZIP 上传最多 50 个成员，解压后的总大小受上传上限的 2 倍约束；
- OCR 和 Plottracer 是常驻共享服务，避免每个 worker 重新加载；
- Qwen、embedding/reranker 和 MatCurvs 模型服务通过共享 MCP/本地服务复用；
- 交互聊天优先级 200，批量任务优先级 60，避免长任务堵住聊天。

当前最重要的优化方向不是盲目加线程，而是：

1. 让 CPU OCR/Plottracer、GPU VLM、LLM 各自有明确并发上限；
2. 批内复用相同文件 SHA-256；
3. 避免三层无界重试；
4. 用真实压力测试找到最小吞吐瓶颈，再决定加 GPU、CPU 还是 worker。

## 二、当前请求链路

```text
浏览器 / 客户端
    │
    ├─ POST /v1/uploads 或 /v1/uploads/archive
    │        文件落到 data/uploads/<user_id>/
    │
    ├─ POST /v1/chat、/v1/chat/batch、/v1/papers/batch
    │        FastAPI 校验参数、身份、活动任务配额
    │
    ▼
SQLite jobs 队列（data/jobs/agent_jobs.db）
    │
    ├─ agent-worker-cpu      → cpu
    ├─ agent-worker-model    → model
    ├─ agent-worker-vision   → vision
    └─ agent-worker-gpu      → gpu
             │
             ├─ Agent 路由 / 固定工具路径
             ├─ MCP HTTP（8103–8109）或受控进程内调用
             ├─ OCR 常驻服务（Unix socket）
             ├─ Plottracer 常驻服务（Unix socket）
             └─ Artifact / 输出目录
    │
    ▼
GET /v1/jobs/{job_id}/events（SSE 实时阶段事件）
```

关键实现位置：

| 模块 | 职责 |
| --- | --- |
| `agent/api.py` | 上传、提交、配额、SSE、结果和 artifact 接口 |
| `agent/job_store.py` | SQLite 状态机、优先级、幂等、租约回收、重试时间 |
| `agent/worker.py` | 按资源类领取任务并执行，批内顺序运行与内容去重 |
| `agent/request_router.py` | 根据消息和附件决定处理路线 |
| `agent/tool_registry.py` | 工具注册、懒加载、策略与传输选择 |
| `mcp_servers/` | 7 个 MCP server 的工具实现，主要走 Streamable HTTP |
| `scripts/local_stack.sh` | API、4 worker、OCR、Plottracer、7 MCP 的本地启动脚本 |

## 三、当前硬限制与默认配置

### 3.1 API 与上传限制

| 项目 | 当前值 | 说明 |
| --- | ---: | --- |
| 单批聊天/图片文件数 | 20 | `ChatBatchCreate.items` 和 worker 双重校验 |
| 单批论文文件数 | 20 | `PaperBatchCreate.items` 和 worker 双重校验 |
| ZIP 成员数 | 50 | 只接受 PDF、PNG、JPG/JPEG、WEBP、TIFF |
| 单文件上传上限 | 256 MiB | `MATERIAL_AGENT_MAX_UPLOAD_BYTES` 可改 |
| ZIP 解压总量 | 上传上限 × 2 | 默认约 512 MiB，超限返回 413 |
| JSON 输入体大小 | 64 KiB 默认 | `MATERIAL_AGENT_MAX_INPUT_BYTES` |
| 每用户活动任务数 | 4 | `MATERIAL_AGENT_MAX_ACTIVE_JOBS`，按 `user_id` 计数 |
| 交互聊天优先级 | 200 | 高于批量任务 |
| 批量任务优先级 | 60 | 防止批量长期占用队列头部 |

活动状态包括 `queued`、`running`、`needs_review`，超过配额时接口返回：

```json
{"detail": "active_job_quota_exceeded"}
```

HTTP 状态为 429。客户端应退避并等待已有任务完成，而不是瞬间重试。

### 3.2 “批内并发”到底有多少

当前一个 20 文件批处理不是 20 路并行：

- `_agent_batch` 对 items 做 `for index, item in enumerate(...)` 顺序执行；
- `_paper_batch` 同样按 item 顺序执行；
- PDF 内部对 Figure/panel 的子处理可通过 `max_workers` 和 `panel_workers` 开到 1–4；
- 多个批次可同时在多个 worker 上运行，但由于默认总配额是 4，一个用户通常最多有 4 个活动批次；
- 默认每个资源类只有一个 worker 进程，因此同时只有一个 `model` 任务、一个 `vision` 任务、一个 `gpu` 任务和一个 `cpu` 任务被领取。

这样可以避免 20 张图瞬间占满显存，也能稳定记录 per-item 状态；代价是单批吞吐不是最高。若压测证明某类资源空闲且队列等待显著，再考虑增加对应资源 worker 副本，而不是盲目提升所有 worker 数量。

## 四、队列、状态机与资源路由

### 4.1 状态机

任务状态包括：

```text
queued → running → succeeded
                 ├→ failed
                 ├→ cancelled
                 └→ needs_review
queued → retry_scheduled → running（到期后）
```

实现细节：

- SQLite `BEGIN IMMEDIATE` 领取任务，避免多个 worker 同时拿到同一 job；
- 队列按 `priority DESC, created_at ASC` 排序；
- worker 运行中定时 heartbeat；
- 超过 `stale_after_seconds` 的任务可被回收；
- `attempt_count >= max_attempts` 后不再重排队；
- 取消请求在 `queued` 与 `running` 阶段都有明确处理；
- `request_id` 用作客户端幂等键，相同请求不会重复建任务。

### 4.2 资源类

| 资源类 | 默认 worker | 典型任务 |
| --- | ---: | --- |
| `cpu` | 1 | 文档解析、manifest、轻量工具、artifact 注册 |
| `model` | 1 | `agent.chat`、`agent.batch` 中的通用 Agent 编排 |
| `vision` | 1 | 图像分析、PDF chart workflow、paper batch |
| `gpu` | 1 | MatCurvs 提取、模型训练、文献 GPU 路径、语义索引 |

真实重模型并不在 worker 内直接常驻，而是由共享服务承载：

- PaddleOCR：Unix socket 常驻，默认绑定 CPU；
- Plottracer：Unix socket 常驻，默认用 `taskset 0-3`、4 线程；
- MatCurvs MCP：HTTP 8105；
- materials-literature MCP：HTTP 8106；
- document MCP：HTTP 8104；
- materials-calc / property / structure / eln：HTTP 8103 / 8107 / 8108 / 8109；
- Qwen3-14B：`llama-server`，本地 OpenAI-compatible 接口，端口 8080。

共享服务的好处是模型只加载一次、版本一致、显存可控、同一次失败有统一降级字段；代价是它们是最可能成为吞吐瓶颈的共享点，因此必须对每个共享服务做并发上限，而不是让 worker 无限并发打进去。

## 五、超时、Max Try 与降级

### 5.1 代表性任务策略

| Operation | 单次超时 | Max Try | 总 deadline | Stale 回收 | 可重试类别 |
| --- | ---: | ---: | ---: | ---: | --- |
| `agent.chat` | 900s | 1 | 900s | 300s | 外层不重试 |
| `agent.batch` | 7200s | 1 | 7200s | 600s | 外层不重试，批内逐项记录 |
| `matcurvs.extract` | 900s | 2 | 1000s | 180s | `timeout`、`model_unavailable` |
| `pdf.chart.workflow` | 1800s | 2 | 1900s | 300s | `timeout`、`model_unavailable` |
| `pdf.document.figures` | 3600s | 2 | 3700s | 300s | `timeout`、`model_unavailable` |
| `paper.batch` | 7200s | 1 | 7200s | 600s | 外层不重试 |
| `document.extract` | 180s | 2 | 400s | 120s | `timeout`、`internal` |
| `literature.search` | 180s | 2 | 400s | 120s | `timeout`、`model_unavailable` |

### 5.2 为什么不能让三层都重试

如果外层 job、Agent 工具、MatCurvs 内部引擎都各自重试 3 次，最坏调用次数会是：

```text
3 × 3 × 3 = 27 次
```

这既浪费 GPU，也让用户长时间看不到明确失败。当前原则是：

1. 外层 job 只在定义好的瞬态错误类别重试；
2. 内层工具重试必须有独立上限；
3. 所有层共同受总 deadline 限制；
4. 输入错误、坐标不足、格式不支持、缺少刻度等确定性失败不重试；
5. 每次实际尝试和降级原因都写进 trace / artifact。

### 5.3 重试和降级的区别

- **重试**：同一操作、同一输入、同一目标，再跑一遍。
- **降级**：操作目标变化，例如从官方 VLM 退到 Plottracer/lite，从真实 x 坐标退到像素坐标，或关闭 dense/rerank 只走 BM25。

降级必须记录 `source`、`coordinate_space`、`retrieval_mode`、限制和人工复核建议；不能把降级结果写成与主路径等价的结果。

## 六、批量客户端应该怎么做

推荐所有批处理客户端采用以下协议：

1. 每批不超过 20 个文件；超过 20 个时由客户端拆成多个批次，而不是改 API 硬塞；
2. 每个文件计算 SHA-256，上传前先去重，批内重复内容只执行一次；
3. 每次提交带稳定 `X-Request-Id`，网络超时可安全重放；
4. 遇到 HTTP 429 使用指数退避，不立刻重试；
5. 用 SSE `GET /v1/jobs/{job_id}/events` 等待任务，不用高频轮询；
6. 保存每个 item 的状态、error_code、trace_id 和文件指纹；
7. 一次提交后如果部分 item 失败，只重跑失败项，并用 `resume_from_job_id` 复用成功项；
8. 下载只取统一 delivery ZIP、summary 和 training manifest，不把每个中间文件都塞进 UI；
9. 对 `degraded` 结果记录原因，不能按“成功”直接进入无审核训练集；
10. 批量模式和交互模式共享同一工具合同，但批量默认偏确定性，减少 LLM 自由发挥。

### 典型批处理命令

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

# 启动并检查整套本地链路
bash scripts/local_stack.sh restart
bash scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready

# 验证队列、重试、Max Try、MCP 和上传约束
$PY scripts/verify_single_host_runtime.py

# 100 张真实图片走完整 HTTP + worker + SSE 链路
$PY scripts/evaluate_matcurvs_test100.py --reuse-uploads

# 各入口基础并发压测
$PY scripts/studio_entry_loadtest.py --entry all --levels 1,2,4 --timeout 240

# 加 cache-bust 防止轨迹缓存掩盖冷启动耗时
$PY scripts/studio_entry_loadtest.py --entry image --levels 1,2,4 --cache-bust
```

## 七、当前实测基线

### 7.1 100 张 MatCurvs 测试集

历史 HTTP 全链路评测文件：

```text
eval/matcurvs_test100_full_final_general_fixes.json
```

记录结果：

| 指标 | 结果 |
| --- | ---: |
| HTTP 完整返回 | 100 / 100 |
| 曲线数匹配 | 100 / 100 |
| 图型匹配 | 95 / 100 |
| 真实 x 轴可用 | 98 / 100 |
| 总耗时 | 306.281 s |
| 平均耗时 | 3.063 s / 图 |
| 轨迹缓存命中 | 0 |
| 批量失败数 | 0 |

说明：该脚本把 100 张图拆成 5 个 20 张的 `/v1/chat/batch` 任务，经真实上传、队列、worker、SSE 和结果接口完成。它不是“20 路并行单图 0.15 秒”的意思，而是该数据集、该版本、该硬件上的端到端起止结果。

### 7.2 当前运行环境快照

2026-12-17 本机观测：

- GPU：NVIDIA GeForce RTX 3090，显存 24 GiB，空闲约 11 GiB，采样时 GPU 利用率 0%；
- CPU：容器可见 15 个逻辑 CPU；
- 内存：宿主可见约 755 GiB，总可用约 694 GiB，无 swap；
- 运行中模型/服务 RSS 粗计：Qwen 约 3.3 GiB，literature 约 2.2 GiB，MatCurvs 约 1.8 GiB，PaddleOCR 约 1.6 GiB，其余 API/worker/MCP 合计约 1–2 GiB。

因此，当前“慢”不能直接归因于内存占满。更应检查：

- Qwen 与 MatCurvs/embedding/reranker 是否竞争同一块 GPU；
- OCR/Plottracer 是否排队或冷启动；
- worker 是否只配置了一个副本导致任务串行；
- 是否无谓地走了 LLM；
- 是否命中了旧轨迹缓存或用错误 `K` 反复追踪。

### 7.3 2026-12-17 图片入口冷缓存并发压测

本次使用 `studio_entry_loadtest.py --entry image --levels 1,2,4 --cache-bust`，所有请求都走上传、任务队列、worker 和 SSE，且通过修改图片角落像素避开旧轨迹缓存。报告：

```text
data/reports/studio_entry_loadtest_20261217T003330Z.json
```

| 并发 | 成功/总数 | 总耗时均值 | P95 总耗时 | 队列等待均值 | 单任务运行均值 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 / 1 | 10.000 s | 10.000 s | 0.003 s | 9.933 s |
| 2 | 2 / 2 | 12.892 s | 16.761 s | 4.283 s | 8.514 s |
| 4 | 4 / 4 | 15.404 s | 24.636 s | 8.863 s | 6.425 s |

这组小样本说明：

- 当前图片入口默认只配置一个 `gpu` worker，并发从 1 提到 4 时，任务会明显开始在队列里等待；
- 并发 4 的吞吐约高于并发 1，但不是 4 倍，因为共享 GPU/OCR/Plottracer 路径存在串行点；
- 如果业务需要 4 路稳定图片并发，应先测 GPU 显存和 OCR/Plottracer 排队，再决定增加 GPU worker、拆分模型服务或给 OCR/Plottracer 增配副本；
- 本次 1/2/4 样本量很小，只适合看趋势，最终容量必须用 20/50/100 文件级别重复压测。

## 八、硬件建议（必须压测确认）

下面的配置是工程建议，不是现有环境的硬性最低要求。

### 8.1 最小演示环境

适合单人、低并发、几十张图、少量文本问答：

```text
CPU：8 核以上
RAM：16 GB 以上
GPU：可选；若使用本地 Qwen/VLM，建议 12 GB 以上显存
存储：50–100 GB SSD
部署：单机 SQLite + 本地文件 + 单 GPU
```

不保证复杂 PDF 批量和多用户并发时的响应速度。

### 8.2 标准单机环境

适合团队演示、常规单机服务、20 文件批处理：

```text
CPU：8–16 物理核 / 16–32 vCPU
RAM：32–64 GB
GPU：16–24 GB 显存（当前 Qwen3-14B Q4 + embedding/reranker + VLM 服务建议至少 24 GB 更稳妥）
存储：NVMe SSD，建议 200 GB 以上
```

建议保留：

- 1 个 API；
- 4 个资源 worker（每个资源类 1 个）；
- OCR/Plottracer 常驻服务；
- Qwen、embedding/reranker、MatCurvs VLM 共享服务；
- 明确的 GPU 准入信号量，避免三个服务同时打满显存。

### 8.3 生产多用户环境

建议拆分为独立服务池：

```text
API / SSE：2+ 副本，放在负载均衡后面
CPU worker：2–8 副本
Vision worker：2–4 副本
Model worker：1–4 副本
GPU worker/模型池：按并发和显存单独扩容
共享 OCR / Plottracer：独立 CPU 池，按队列扩容
数据库：PostgreSQL 15+（替代单机 SQLite）
缓存/分布式锁：Redis（可选，但多机强烈建议）
对象存储：MinIO / S3 保存上传、panel、overlay、CSV、XLSX、ZIP
监控：请求耗时、队列等待、worker 心跳、GPU/CPU/RAM、429、超时、OOM、degraded
```

多机后不能再共享同一个 SQLite 文件。需按 `docs/SQL_AND_STORAGE_DEPLOYMENT.md` 迁移到 PostgreSQL `FOR UPDATE SKIP LOCKED`，并将大文件从本地路径迁到对象存储。

### 8.4 容量估算方法

不要只按“图片数”估机器，应该按瓶颈阶段算：

```text
总吞吐 ≈ min(
  CPU 解析能力,
  OCR 服务能力,
  Plottracer 服务能力,
  VLM 曲线追踪能力,
  LLM 回答能力
)
```

举例：如果单张图 OCR 需要 1 秒、曲线追踪需要 2.5 秒，而 LLM 不参与确定性提取，则最终主瓶颈通常不是 LLM；如果所有问题都经过 Qwen，则模型服务会成为新的串行点。

压测时至少记录：

- P50 / P90 / P95 端到端耗时；
- 单图耗时与批次总耗时；
- 队列等待时间；
- 每秒处理张数/每分钟完成任务数；
- CPU 使用率与线程数；
- GPU 显存峰值、利用率和 OOM 次数；
- OCR/Plottracer 等待队列；
- HTTP 429、超时、失败、降级、人工复核比例；
- 曲线数匹配、图型匹配、真实 x 轴可用率。

## 九、建议压测矩阵

建议用同一个测试集，按下面矩阵跑，而不是只测一次平均时间：

| 维度 | 建议档位 |
| --- | --- |
| 并发任务数 | 1、2、4、8 |
| 单任务文件数 | 5、10、20 |
| 总文件数 | 20、50、100、200 |
| 类型 | 纯图片、纯 PDF、混合 ZIP |
| 缓存 | 允许缓存、`--cache-bust` 冷缓存 |
| 图型 | XRD、Raman、XPS、EIS、SEM、未知类型 |
| 输入质量 | 清晰图、低分辨率图、复杂多 panel 图 |

每一档至少跑两遍：

1. 冷缓存/新内容指纹，测真实处理速度；
2. 热缓存，测复用和交互体验。

## 十、故障与退避策略

| 现象 | 常见原因 | 正确处理 |
| --- | --- | --- |
| HTTP 429 `active_job_quota_exceeded` | 用户已有 4 个活动任务 | 指数退避，不创建更多批次 |
| HTTP 413 | 文件或 ZIP 解压超限 | 客户端拆包或压缩/缩小文件 |
| HTTP 400 `archive_member_limit` | ZIP 超过 50 成员 | 拆成多个 ZIP |
| job `total_deadline_exceeded` | 总预算耗尽 | 查看 trace 和阶段耗时，不原样无限重放 |
| `iterations_exhausted` / Max Try | 工具反复失败 | 区分瞬时错误与输入/配置错误 |
| `degraded` | 坐标、引擎、角色或资源不足 | 保留原因，走人工复核或补充标定 |
| GPU OOM | 多个模型并发驻留/请求叠加 | 一次有限重试，仍失败则降级或拒绝，不循环重试 |
| 长时间 `queued` | worker 少、优先级低或前序任务过长 | 看队列和资源占用，优先查瓶颈再扩容 |

## 十一、上线检查清单

- [ ] 已设置 `MATERIAL_AGENT_API_KEY`，公网访问经过 TLS 和反向代理。
- [ ] MCP 仅监听本机或受信网络，不直接暴露 8103–8109。
- [ ] `data/`、模型、训练结果和日志使用持久化卷。
- [ ] `MATERIAL_AGENT_MAX_ACTIVE_JOBS`、上传大小和 ZIP 限制与业务匹配。
- [ ] 用 `--cache-bust` 跑过冷缓存评测。
- [ ] 压测过并发 1/2/4/8，并保存报告。
- [ ] 明确记录当前硬件型号、显存、CPU 和模型量化版本。
- [ ] 所有 `degraded` 和 `needs_review` 有复核入口。
- [ ] 没有把 `model_unavailable`、超时或 OOM 无限重试。
- [ ] 多机部署前已迁移 PostgreSQL、Redis（按需）和对象存储。

## 十二、相关文档

- `docs/KNOWN_ISSUES_AND_FIX_REGISTER.md`：历史问题、根因和通用修复总账
- `docs/SINGLE_HOST_RELIABILITY.md`：单机状态机、租约、重试基础验证
- `docs/PERFORMANCE_CACHE.md`：共享服务、懒加载、缓存与性能
- `docs/SQL_AND_STORAGE_DEPLOYMENT.md`：PostgreSQL、Redis、MinIO 迁移
- `docs/PRODUCTION_MIGRATION_PLAIN_LANGUAGE.md`：生产化迁移的大白话说明
- `docs/STUDIO_WORKSPACE.md`：Studio 批量入口与交付包结构
- `docs/PAPER_AUTOMATION_WORKFLOW.md`：论文批量处理接口与产物
- `docs/TOOL_CONTRACTS_AND_TRACING.md`：工具 envelope、超时、Max Try 与 trace
