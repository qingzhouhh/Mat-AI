# Mat-AI 生产化迁移说明（大白话版）

更新日期：2026-12-15

## 1. 一句话解释

“生产化迁移”不是把模型换个更好的，也不是给演示页换个皮肤，而是把现在这套
“一台机器、一个目录、一个 SQLite 文件、几个本机进程”的演示系统，改成：

- 多个用户同时用不会互相串数据；
- 多台机器上的 worker 可以一起领任务；
- 服务重启、机器宕机后任务能恢复；
- 大文件不堆在数据库和本地磁盘里；
- 账号、权限、配额、操作记录可控；
- 出问题能查日志、能重试、能回滚、能备份恢复。

一句话：

> 把“能跑的科研 Demo”变成“别人可以放心长期使用的科研服务”。

它做的是系统工程，模型只是其中一个部件。

## 2. 当前实现与生产目标的差别

当前单机演示栈：

```text
FestAPI / Studio / CLI
  -> SQLite job/trace/ELN/review
  -> 本地 worker 进程
  -> data/artifacts、data/documents、data/uploads 本地目录
  -> 本机 llama-server、OCR、Plottracer、7 个 MCP Server
```

生产目标架构：

```text
Studio / CLI / 外部系统
  -> 反向代理 + TLS + 身份认证
  -> FastAPI 服务
  -> PostgreSQL：任务、事件、artifact 元数据、复核、CIF、ELN、审计
  -> Redis（可选）：短期队列、限流、租约辅助
  -> MinIO / S3 / OSS：PDF、图片、曲线 JSON/CSV/XLSX、overlay、ZIP
  -> CPU / GPU / OCR / Plottracer / 模型 worker 资源池
  -> 本地或远端 MCP Server / 模型 Provider
```

当前仓库已经提供目标数据库 DDL：

```text
deploy/postgres/schema.sql
```

但这点必须说清楚：

> **当前运行代码仍然使用 SQLite 和本地文件；`schema.sql` 是迁移目标契约，不是已经在线使用的 PostgreSQL。**

## 3. 生产化要做的六类工作

### 3.1 SQLite 换成 PostgreSQL

要做的事：

- 把 job、job event、artifact 元数据、review、CIF 审核、ELN、audit 等表迁到 PostgreSQL；
- 用数据库事务保证“创建任务、记录事件、登记 artifact”不会一半成功一半失败；
- 用 `FOR UPDATE SKIP LOCKED`、心跳、租约和 `attempt_count` 做多 worker 抢任务；
- 用 `request_id`、`idempotency_key` 防止网络重试导致重复任务或重复实验记录；
- 保留旧 SQLite 数据的导出和迁移脚本；
- 迁移期间允许只读旧数据或影子写入，避免一刀切。

难点不在 SQL 语法，而在：

- 旧任务字段和旧结果 JSON 的兼容；
- 迁移中断后的续跑；
- 多 worker 同时更新同一个 job 时不能丢状态；
- SSE 重连后能从 `job_events` 补发事件；
- 出错后不能产生“任务失败但 artifact 已登记”的脏状态。

### 3.2 本地文件换成 MinIO / S3

要做的事：

- 建立“控制面/数据面分离”：
  - PostgreSQL 只存状态、摘要、哈希、对象路径、置信度、坐标空间、审计信息；
  - 大文件存对象存储，例如 PDF、panel、overlay、CSV、XLSX、ZIP。
- 用内容哈希和 `object_key` 做去重、引用和生命周期管理；
- 下载改为后端签名下载或流式下载，不把公共磁盘目录直接暴露给用户；
- 临时文件、上传文件、最终 artifact 分目录，清理规则明确；
- 保留本地文件模式，作为离线部署和小规模试点方案。

难点是“统一文件引用”：

当前很多工具会把本地路径直接写进结果 JSON。生产迁移不能只把文件搬走，
还要让任务、工具、artifact、复核和前端都通过同一个 `artifact_id` 或
`object_key` 找文件，而不是各自拼本地路径。

### 3.3 本机 worker 换成可恢复的队列与资源池

生产环境不能假设“进程一直不走”。要做：

- 任务有明确状态：`queued / running / succeeded / failed / cancelled / retry_scheduled`；
- worker 定时写心跳；心跳超时后，任务可被其他 worker 接管；
- 限制最大尝试次数，避免坏任务无限重试；
- 区分资源类型：
  - CPU：解析、轻量计算；
  - GPU/vision：VLM 计数、分类、校准；
  - OCR：常驻 OCR 服务；
  - Plottracer：常驻曲线追踪服务；
  - model：Qwen Provider；
- 每个资源池有自己的并发数，避免 PDF 批处理把 GPU 或 OCR 打满；
- 失败要记录“失败阶段、错误码、是否可重试”，不是只留下一个 `None`；
- 对必要任务保留人工复核队列。

### 3.4 API Key 换成正式登录和权限

当前本地页面用 API Key 或空 key，适合演示。生产至少要补：

- OIDC / SSO / 企业账号登录；
- RBAC：普通用户、复核员、管理员；
- 配额：每日任务数、并发数、存储量、可访问工具；
- 用户目录和对象前缀隔离，不能通过路径参数读别人的文件；
- 所有上传、删除、工具调用、审核、下载写审计日志；
- 敏感配置放 Secret Manager 或环境变量，不写进仓库和页面。

### 3.5 基础运维能力

演示环境常常只看“进程在不在”。生产还要有：

- TLS 和反向代理；
- `/health`、`/ready` 区分“进程活着”和“依赖真正可用”；
- 指标：任务耗时、排队时长、失败率、资源池占用、OCR/Plottracer 延迟；
- 日志：按 `job_id`、`trace_id`、`user_id` 串起来；
- 定期备份 PostgreSQL 和对象存储；
- 定义 RPO/RTO，即“最多丢多少数据”和“多久恢复”；
- 灰度发布、版本兼容和回滚方案；
- 失败任务的重放、取消、补偿和人工接管入口。

### 3.6 把外部依赖封装清楚

生产化过程中，模型和工具都不能散落在业务代码里：

- 模型调用统一走 `ChatProvider / QwenProvider`；
- 数值工具和解析工具继续通过 MCP 暴露；
- 确定性的坐标提取、峰检测、XRD 计算不交给 LLM 猜；
- LLM 只做意图理解、工具编排和结果解释；
- 第三方在线文献、Materials Project 等外部数据源必须可选、可降级、可记录
  是否真的调用成功。

## 4. 好不好做？大概多久？

结论：**中等难度，工程量大，但路线清楚，难点不在模型本身。**

### 4.1 单用户 / 内网试点

目标：一台服务器，多人少量使用，能部署、能备份、能恢复。

范围：

- PostgreSQL；
- MinIO 或兼容 S3；
- worker 租约和心跳；
- API Key 改成最小权限认证；
- 基础健康检查、日志、备份脚本。

估算：**2～3 周**，前提是当前本地工具链稳定、测试能跑通。

### 4.2 多用户 / 跨机 / 高可用

范围：

- 多 worker 跨主机；
- Redis 或可靠队列；
- OIDC/RBAC/配额/审计；
- 监控告警；
- 对象存储生命周期和签名下载；
- 无中断备份恢复；
- 灰度与回滚；
- 压测和安全检查。

估算：**4～8 周**；如果还要接入企业 SSO、正式域名、专有数据源和
人工审批流程，再加 **1～2 周**。

## 5. 真正难的地方

真正容易被低估的是下面几件事：

1. **幂等和重试**：同一请求重发两次，不能生成两份任务、两份 CSV、两份 ELN。
2. **一致性**：任务报成功时，artifact 元数据、文件对象、摘要必须一致。
3. **旧数据兼容**：老 job、老 JSON、老本地路径不能迁移后全部失效。
4. **工具契约**：不同工具的坐标空间、错误格式、超时和降级必须统一。
5. **对象存储改造**：从“本地路径思维”改成“artifact_id/object_key 思维”。
6. **可观测性**：一次 PDF 任务为什么慢，要知道卡在解析、定位、OCR、VLM、
   Plottracer 还是模型解释。
7. **人工复核**：degraded 结果不能被页面上当成成功；复核记录要能追到原图、
   原 panel、原曲线和原参数。

LLM 不是主要难点。把模型换成更大的模型很容易，但把任务、文件、权限、重试和
审计做好，才是生产化的核心价值。

## 6. 推荐迁移顺序

### 第 0 阶段：先冻结契约

- 固定现有 REST/MCP 输入输出 schema；
- 跑完整测试，记录当前基线；
- 标出哪些字段是物理坐标、哪些是像素、哪些是摘要；
- 明确“degraded 不等于成功”。

### 第 1 阶段：数据库与存储抽象

- 给 job、artifact、review、CIF、ELN 加统一仓储接口；
- 先完成 SQLite → PostgreSQL；
- 再完成本地路径 → MinIO/S3；
- 保留“本地模式”和“对象存储模式”切换开关。

### 第 2 阶段：队列与 worker 可靠性

- 上数据库租约或 Redis 队列；
- 心跳超时接管；
- Max Try、失败阶段、幂等键；
- SSE 事件落库并支持重连补发。

### 第 3 阶段：身份、权限和配额

- OIDC / RBAC；
- 用户目录隔离；
- 工具白名单与配额；
- 审计日志。

### 第 4 阶段：运维和上线

- 指标、日志、告警；
- 备份恢复演练；
- 压测幂等和跨用户隔离；
- 灰度发布和回滚。

## 7. 上线验收清单

至少要验证：

- [ ] 同一 `request_id` 发两次只产生一个任务；
- [ ] 服务重启后，运行中任务能按租约恢复或被明确标记失败；
- [ ] SSE 断线重连能补发事件，不丢最终结果；
- [ ] 用户 A 无法通过参数读取用户 B 的上传或 artifact；
- [ ] 本地文件和对象存储两种模式生成的摘要一致；
- [ ] degraded 结果在 API、页面和导出清单中仍然保持 degraded；
- [ ] 失败任务不会留下未登记的孤立文件；
- [ ] PostgreSQL 备份 + 对象存储备份可恢复；
- [ ] 压测下 OCR、Plottracer、GPU 和模型服务不被单类任务打满；
- [ ] 旧版 SQLite 数据和旧 artifact 引用可读，且有回滚路径。

## 8. 当前已经有什么、还缺什么

已经具备：

- PostgreSQL 目标 DDL；
- 本地 SQLite 运行版；
- 本地 content-addressed artifact；
- worker lease/heartbeat 思路和单机运行；
- MCP 工具注册与统一信封；
- 降级状态、复核队列、trace 记录的基础；
- 单机部署和测试脚本。

还未完成：

- 运行代码真正切到 PostgreSQL；
- 对象存储真正上线；
- 多主机/高可用队列；
- OIDC/RBAC/配额；
- 完整监控、告警、备份恢复演练；
- 生产级密钥管理和发布回滚。

因此，文档里必须区分“设计目标”和“已经上线”。当前仍应称为
**单机可运行、具备生产化演进基础的科研 Agent**，而不是声称已经是生产集群。

相关参考：

- [SQL_AND_STORAGE_DEPLOYMENT.md](SQL_AND_STORAGE_DEPLOYMENT.md)
- [AGENT_DEPLOYMENT_STATUS.md](AGENT_DEPLOYMENT_STATUS.md)
- [SINGLE_HOST_RELIABILITY.md](SINGLE_HOST_RELIABILITY.md)

