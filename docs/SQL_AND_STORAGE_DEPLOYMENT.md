# SQL 与存储部署方案

更新日期：2026-12-15

## 1. 当前单机实现与目标架构

当前本地演示栈已经可用：

```text
Agent jobs / trace       data/jobs/agent_jobs.db       (SQLite)
ELN 实验记录             data/eln/materials_agent.db   (SQLite)
人工复核队列             data/jobs/agent_jobs.db       (同库表)
CIF 审核索引             data/cif_library/library.json + 不可变 CIF 文件
Artifact 原文件          data/artifacts/               (内容寻址文件)
Worker 状态              本地进程 + DB lease/heartbeat
```

这适合单机、面试演示和离线环境。它的边界是：多个 worker 跨主机同时写 SQLite
容易锁冲突，且本机磁盘没有跨机容灾。

生产目标架构：

```text
FastAPI / CLI / Studio
  -> PostgreSQL 15+       控制面：job、artifact 元数据、review、CIF、ELN、audit
  -> Redis                队列、租约、限流、短期状态（可选）
  -> MinIO / S3 / OSS     大对象：PDF、图片、curve JSON、CSV、XLSX、overlay
  -> 独立 worker          按 CPU / GPU / vision / model 资源池消费
```

当前仓库已提供生产 DDL：

```text
deploy/postgres/schema.sql
```

**重要边界**：当前运行代码仍使用 SQLite；`schema.sql` 是生产迁移目标契约，
不是“已经把代码切成 PostgreSQL”。文档不会把设计态写成已上线态。迁移步骤见
第 7 节。

## 2. 为什么数据库不存曲线和原文件

一条 300 点曲线 JSON 可能只有几十 KB，但一篇 PDF 可以生成几十个 panel、
overlay、CSV、XLSX 和多个 JSON。如果把完整点集/二进制塞进 `jobs.result_json`
或 PostgreSQL 的 JSONB：

- job 查询会把大字段反复读出，拖慢列表接口；
- 数据库备份体积暴涨；
- SQLite 写锁持续时间更长；
- 无法利用对象存储的分片、生命周期和 CDN；
- 同一 artifact 被多个记录引用时会产生重复副本。

因此采用控制面/数据面分离：

```text
PostgreSQL 存：状态、摘要、置信度、坐标空间、SHA-256、object_key、审计
MinIO/S3 存：原始 PDF/图片、curve JSON、CSV/XLSX、overlay、ZIP
```

数据库只保存轻量引用，例如：

```json
{
  "artifact_id": "art_...",
  "artifact_type": "curve_json",
  "sha256": "...",
  "byte_size": 18320,
  "object_key": "users/web-chat-user/jobs/job_.../curves/p4_f3_1.json",
  "metadata": {"filename": "p4_f3_1.json"}
}
```

## 3. 表结构说明

`deploy/postgres/schema.sql` 包含 12 张表：

### 3.1 任务与事件

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `jobs` | 持久化长任务状态 | `status`、`resource_class`、`priority`、`attempt_count`、`heartbeat_at` |
| `job_events` | 可回放 SSE/审计事件 | `event_type`、`payload_json`、`created_at` |

`jobs.status` 约束为：`queued / running / succeeded / failed / cancelled /
retry_scheduled`。`request_id` 唯一，支持客户端幂等重放。

### 3.2 Artifact

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `artifacts` | 对象元数据与溯源 | `artifact_id`、`sha256`、`object_key`、`coordinate_space`、`confidence` |

`object_key` 与 `sha256` 建索引；大文件不在表内。

### 3.3 人工复核

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `reviews` | 统一复核队列 | `scope`、`status`、`decision`、`corrections_json` |

同一个 `(job_id, item_key)` 唯一，避免同一面板重复入队。CIF 审核使用
`scope=cif_phase`，曲线/图例/坐标修正使用 `scope=tool_result` 或其他领域 scope。

### 3.4 CIF 物相库

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `cif_phases` | 上传/审核状态与结构摘要 | `phase_id`、`formula`、`status`、`sha256`、`object_key`、`license` |
| `cif_review_events` | CIF 审核历史 | `phase_id`、`decision`、`reviewer`、`notes` |

`sha256` 唯一，实现幂等去重。上传默认 `pending_review`，只有 approved 可进入 XRD
catalog。

### 3.5 ELN

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `eln_projects` | 项目 | `project_id`、`title` |
| `eln_samples` | 样品与目标化学式 | `sample_id`、`formula` |
| `eln_experiments` | 配方、工艺、结果、证据 | `recipe_json`、`process_json`、`evidence_json`、`idempotency_key` |
| `eln_measurements` | 表征/计算结果引用 | `kind`、`artifact_id`、`artifact_sha256` |
| `eln_approvals` | 审批流水 | `action`、`decision`、`approver` |

`eln_experiments.idempotency_key` 和 `eln_approvals.idempotency_key` 都是部分唯一
索引，避免网络重试导致重复实验记录。

### 3.6 草稿与审计

| 表 | 作用 | 关键字段 |
| --- | --- | --- |
| `recipe_drafts` | PDF 配方草稿及审核状态 | `source_sha256`、`status`、`payload_json`、`reviewed_by` |
| `audit_log` | 通用操作审计 | `actor`、`action`、`target_type`、`target_id` |

## 4. 初始化 PostgreSQL

```bash
export DATABASE_URL='postgresql://mat_ai:CHANGE_ME@127.0.0.1:5432/mat_ai'

psql "$DATABASE_URL" -v ON_ERROR_STOP=1 \
  -f deploy/postgres/schema.sql
```

验证表：

```bash
psql "$DATABASE_URL" -c '\dt'
psql "$DATABASE_URL" -c '\d+ jobs'
```

建议数据库参数：

- PostgreSQL 15+；
- 开启 TLS（跨主机时）；
- `application_name=mat-ai-api` 或 worker 名，方便慢查询定位；
- 数据库用户只授予应用需要的最小权限；
- 生产环境不要使用 DDL 里的示例口令，凭据放在 secret manager / 环境变量。

## 5. 队列与租约怎么写

PostgreSQL 可以先做可靠队列，不强制立即引入 Redis：

```sql
WITH next_job AS (
    SELECT job_id
    FROM jobs
    WHERE status = 'queued'
       OR (status = 'running' AND heartbeat_at < now() - interval '3 minutes')
    ORDER BY priority DESC, created_at
    FOR UPDATE SKIP LOCKED
    LIMIT 1
)
UPDATE jobs
SET status = 'running',
    started_at = COALESCE(started_at, now()),
    heartbeat_at = now(),
    attempt_count = attempt_count + 1
FROM next_job
WHERE jobs.job_id = next_job.job_id
RETURNING jobs.*;
```

运行时约定：

- worker 领取后每 15–30 s 更新 `heartbeat_at`；
- `heartbeat_at` 超过阈值视作 lease 过期，可重新入队；
- `attempt_count >= max_attempts` 不再自动重试，转 `failed`；
- 写操作（ELN、审批、CIF 审核）必须带 `idempotency_key`；
- 任务事件写入 `job_events`，SSE 只推送真实事件，不伪造百分比；
- Redis 可在多 worker 规模上替代轮询并做分布式锁/限流，但数据库状态仍是事实
  来源，不能只存在内存队列。

## 6. MinIO / S3 对象布局与保留策略

推荐 key 规则：

```text
users/{user_id}/uploads/{sha256[:16]}_{safe_filename}
users/{user_id}/jobs/{job_id}/figures/{filename}
users/{user_id}/jobs/{job_id}/panels/{filename}
users/{user_id}/jobs/{job_id}/curves/{filename}
users/{user_id}/jobs/{job_id}/overlays/{filename}
users/{user_id}/jobs/{job_id}/bundle.zip
cif/library/{status}/{phase_id}.cif
```

写入顺序必须是“先对象存储，后 DB 元数据”：

1. 上传对象到 MinIO/S3，得到 `object_key` 和 SHA；
2. 写入 `artifacts` / `cif_phases`；
3. 如果 DB 写失败，保留对象供重试清理，不能留下指向不存在对象的数据库记录。

建议保留策略：

- `blobs/` 原始上传：按项目配置保留 30/90/180 天；
- `jobs` 事件：保留 30 天热数据，更久归档；
- 曲线交付 artifact：与 ELN 关联时长期保留，否则按项目策略；
- `review_queue`：至少保留到人工复核完成 + 审计期；
- 删除采用“标记 + 延迟清理”，避免误删正在被 ELN 引用的对象。

## 7. 从 SQLite 迁移到 PostgreSQL 的落地步骤

1. **先加 repository 接口**：把 `agent/job_store.py`、ELN、review、CIF 的读写
   抽象成接口，SQLite 和 PostgreSQL 各实现一份；
2. **双写/影子读**：新任务先写 PostgreSQL，再异步镜像回 SQLite；用 SHA 和
   `request_id` 对齐，不能靠自增 ID；
3. **队列切换**：CPU/GPU worker 通过 `resource_class` 和 `FOR UPDATE SKIP LOCKED`
   领取任务；
4. **对象存储切换**：artifact store 抽象为本地文件和 S3 两实现，先用内容寻址
   校验一致性；
5. **灰度切换**：新 job 走 PostgreSQL，旧 job 仍可读 SQLite，完成后再停止双写；
6. **回滚预案**：保留 SQLite 快照和对象清单，确保能回退到单机演示。

不要直接让所有业务代码到处写 SQL；否则以后换库或做测试会再次变复杂。

## 8. 备份、监控与安全

最低要求：

- PostgreSQL 每日全量 + WAL 归档；
- MinIO/S3 开启版本或跨区域备份；
- 定期做恢复演练，而不只是备份成功；
- `audit_log` 记录 CIF 审核、ELN 提交、审批和删除；
- Prometheus 指标：每类 job 的 p50/p95、队列长度、重试率、降级率、复核率、
  artifact 体积、数据库连接池使用率；
- 反向代理只暴露 HTTPS 和明确 API；MCP/数据库/对象存储留在私网；
- 认证与权限从本地 `admin/local` 升级到 OIDC/RBAC，并限制每用户并发、上传
  大小和存储配额；
- 不把 `MATERIALS_PROJECT_API_KEY`、数据库密码、MCP token 写进前端或日志。

## 9. 面试一句话

> 单机版本用 SQLite 和本地内容寻址文件，保证可复现和零依赖；生产版本把
> 控制面迁到 PostgreSQL、对象存储迁到 MinIO/S3、队列可按规模引入 Redis。
> 大曲线和 PDF 不进数据库，数据库只存 SHA、object key、状态、置信度和审计，
> 这样 job 列表快、备份小、也能做人审和溯源。
