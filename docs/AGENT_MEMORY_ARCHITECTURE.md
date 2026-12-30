# Mat-AI Agent Memory 架构与 Opt-in 集成初版

> **当前状态：opt_in_runtime_prototype。** `agent/memory/` 已实现独立的 SQLite/FTS5 Memory Service，并新增默认关闭的 Worker 上下文集成与受现有鉴权保护的 opt-in REST 管理入口：显式启用且配置隔离数据库后，Worker 在调用 Agent 前装载有界 Context Pack，调用方可通过 REST 查询状态、提交候选、查看 Memory 侧审核队列、显式审核并以只读方式预览召回；召回内容只标记为 `context_only`，不进入工具 Evidence，也不代表科学验证结果。REST `/v1/chat` 与批量对话可显式传递 `project_id`；目前仍没有 Studio Memory 页面、MCP 管理端点、REST 完整 CRUD/历史接口、自动候选提取或统一 Review Store 映射，因此不能宣称生产长期记忆已上线。

![Mat-AI Agent Memory 架构与隔离初版](assets/agent_memory_target_architecture.svg)

图中实线部分表示现有入口、Agent 和权威证据源；紫色虚线区域表示已实现、默认关闭且需显式启用的 Memory 集成层。Memory 只向调用方提供有来源、有版本、受项目权限约束的上下文，不替代 Tool、ELN、文献或材料数据库的重新核验。

## 1. 为什么需要独立的 Memory 层

Mat-AI 当前已经有文件、任务和审计设施，但它们各自回答的问题不同：

| 现有组件 | 当前职责 | 为什么不能直接当作长期记忆 |
| --- | --- | --- |
| 对话历史 / `TaskContext` | 当前请求的有限上下文、路由和附件信息 | 生命周期限于请求或任务，不是跨会话项目上下文 |
| Job Store | 任务排队、状态、重试、心跳、取消和事件 | 保存的是执行状态，不代表用户确认过的项目知识 |
| Trace Store | 工具调用、模型调用、错误和证据链 | 是调用记录，不是已经审核的事实或偏好 |
| Artifact | 文件产物、哈希、来源和下载 | 是原始结果存储，不是按项目和语义组织的可检索记忆 |
| Review / Revision | 人工决策和不可变修订 | 是审核机制，不是完整的召回、冲突、过期和遗忘策略 |
| ELN | 实验事实与实验记录的权威来源 | 领域权威库；Memory 只能引用，不能用摘要替代 |
| 文献 / 材料数据库 | 可靠知识和结构化证据来源 | 回答“有哪些证据”，不回答“这个用户或项目已经确认了什么” |

因此，Memory 的职责是帮助 Agent 跨会话延续**该项目和用户的工作**。它不替代 ELN、文献库、材料数据库、Trace 或 Artifact，也不把大模型摘要自动升级为科学事实。

## 2. 与 Knowledge / Evidence 的边界

- **Knowledge / Evidence** 回答：“有哪些可靠材料事实和证据？”
- **Memory** 回答：“这个用户或项目此前做过什么、确认过什么、当前推进到哪里、下一步要继续什么？”
- ELN、原始实验数据、计算任务及其输入、文献原文和原始 Artifact 是权威来源。Memory 保存结构化引用和项目上下文，不复制或覆盖权威值。
- 检索到一条 Memory 只表示 Agent 理解了先前上下文；若答案依赖材料数值或科学结论，Agent 仍需回到相应证据或工具核验。

## 3. 五类逻辑记忆

底层可以复用同一套存储服务，但逻辑职责必须区分：

| 逻辑类型 | 内容示例 | 默认范围 | 当前状态 |
| --- | --- | --- | --- |
| Working Memory（工作记忆） | 当前问题、附件、计划、尚未完成的工具调用 | session / task | 现有对话历史和 `TaskContext` 是有限实现，不等同长期记忆 |
| Episodic Memory（情景记忆） | 某次 XRD 分析、某篇论文解析、一次失败调用、一次实验讨论 | user / project | opt-in prototype；显式 `memory_type=episodic` 可存取 |
| Semantic Memory（语义记忆） | 经证据支持、可复用的材料事实或项目结论 | project 优先 | opt-in prototype；默认 `scientific_validity_status=not_verified` |
| Procedural Memory（程序记忆） | 用户确认的输出规则、分析方法约定、审核偏好 | user / project | opt-in prototype；需要来源，用户确认不等于科学验证 |
| Project Memory（项目记忆） | 项目目标、材料体系、假设、决策、进度和产物引用 | project | opt-in prototype 通过 `scope=project` 组织；不是独立 `memory_type` |

Working Memory 继续主要由当前会话上下文、Job 输入和 `TaskContext` 提供，不需要把完整聊天记录重复写入长期存储。

## 4. 写入流程与准入规则

```text
对话 / 工具结果 / Trace / Artifact / ELN / 文献引用
  -> 按显式策略提取候选记忆
  -> 去重、实体规范化与项目归属
  -> 来源、时间、权限和敏感级别检查
  -> 冲突与时效检查
  -> 规则准入或人工审核
  -> 写入版本记录、关系与检索索引
  -> 保存审计事件
```

### 4.1 不自动记忆所有内容

- 不把每次对话结束后的全文摘要写入长期记忆。
- 一次普通计算（例如“计算 LiFePO4 的摩尔质量”）默认不成为长期记忆。
- “本项目以后统一使用实验测得的晶胞参数”这类用户明确确认的项目规则，可以作为 Procedural Memory 候选。
- “CIF 缺少晶格参数导致本次计算失败”可以作为 Episodic Memory，但不能自动变成适用于所有 CIF 的普遍规则。
- 模型生成的项目总结只有在关联原始证据、满足准入条件并完成必要审核后，才可能成为 Semantic Memory；单独的模型总结不能作为 `verified` 依据。

### 4.2 来源要求

每条重要记忆至少需要一个可追溯来源：

- 用户明确确认事件或项目决策记录；
- `Trace`、`Artifact` 或计算任务的稳定标识；
- ELN 实验记录或审批记录；
- 文献、Figure、Panel、曲线或本地数据记录；
- 结构化工具结果及其输入指纹。

没有来源的候选只能保持 `candidate` 或 `rejected`，不能升级为已确认事实。用户偏好可以由用户确认事件作为来源，但其科学有效性和用户确认状态必须分开表达。

### 4.3 冲突、版本与删除

- 冲突记录不合并成一个确定事实；双方保留来源并标记 `contested`。
- 新目标替代旧目标时使用不可变版本和 `superseded_by`，不能静默覆盖旧目标。
- 过期或被撤销的记忆保留版本、状态和审计事件；基于权限的删除采用撤销标记或受控清理策略。
- 项目 A 的记忆不得因材料名称相同而泄漏到项目 B；跨项目复用必须由用户显式授权。
- 历史记忆引用的模型、数据或工具版本发生变化时，召回结果必须提示版本差异。

## 5. 读取流程与 Context Pack

```text
新任务
  -> 识别用户、项目、任务和材料实体
  -> 按 user / project / session 范围与权限过滤
  -> 用 SQL + FTS5 做结构化与关键词检索
  -> 过滤状态、有效期、敏感级别和冲突
  -> 排序并构造有界的 Context Pack
  -> Agent 规划与工具调用
  -> Verifier 核对证据
  -> 回答并写回 Trace
```

`Context Pack` 是从记忆服务装载给 Agent 的受限视图，不是数据库直连。它至少应保留：

- `memory_id`、版本和类型；
- 可读内容和项目归属；
- 状态、有效期和冲突提示；
- 来源引用和必要的限制；
- 是否需要返回权威工具重新核验。

检索排序可综合相关性、时效、状态和项目范围，但相关性高不等于科学正确。Memory 不能替代当前查询，也不能让 Agent 跳过 Verifier。

## 6. MemoryItem 建议契约

建议以追加版本的方式保存，最小字段如下：

| 字段 | 说明 |
| --- | --- |
| `memory_id` | 稳定唯一标识；版本更新不改变对象身份 |
| `version` | 单调递增版本号 |
| `memory_type` | `episodic` / `semantic` / `procedural`；Working 由运行上下文提供 |
| `scope` | `user` / `project` / `session` |
| `scope_id` | 对应用户、项目或会话标识 |
| `project_id` | 项目范围；项目级记忆必填 |
| `subject` / `predicate` / `object` | 可选的结构化三元组，例如 `LLZO / research_target / Al-doped garnet` |
| `content` | 人类可读描述，不替代结构化字段 |
| `source_refs` | 来源类型、稳定 ID、定位信息和可选哈希 |
| `status` | `candidate` / `accepted` / `rejected` / `contested` / `superseded` / `revoked` |
| `admission_basis` | 规则准入或用户确认依据，例如 `user_confirmed`、`evidence_backed`、`reviewed` |
| `confidence` | 提取或关联置信度，**不是真实性概率** |
| `scientific_validity_status` | `verified` / `not_verified` / `not_applicable` / `contested`；与用户确认分开 |
| `valid_from` / `valid_to` | 事实或规则的适用时间；未知时明确为空，不猜测 |
| `created_at` / `updated_at` | 审计时间 |
| `sensitivity` | 访问控制级别 |
| `supersedes` / `superseded_by` / `conflicts_with` | 版本和冲突关系 |

示例：用户明确确认一个项目目标时，`admission_basis` 可以是 `user_confirmed`，项目范围有效；这不表示该目标的科学假设已被验证，所以科学有效性应单独记录，而不是把 `confidence` 写成“100% 正确”。

### 6.1 Opt-in Agent / Worker 集成

Worker 的 `_agent_prompt` 是当前接入点。集成由 `agent/memory/runtime.py` 负责，默认不启用：

| 环境变量 | 行为 |
| --- | --- |
| `MATERIAL_AGENT_MEMORY_ENABLED` | 默认关闭；仅接受 `true/false/1/0/on/off`。未启用时不打开或创建数据库，也不改变提示词 |
| `MATERIAL_AGENT_MEMORY_DB_PATH` | 启用时必填，必须是显式隔离 SQLite 文件；拒绝 `:memory:`、`file:` URI，以及 Job/Trace/Review/ELN 数据库路径 |

启用后的执行顺序：

1. Worker 按当前请求文本、`user_id`、`session_id` 和可选显式 `project_id` 调用 `load_memory_context`；
2. 仅 `accepted` / `contested` 且未过期的 Memory 可被召回，候选和撤销项不会进入 Context Pack；
3. 召回结果渲染为“受控 Agent Memory Context”，明确写出 `memory_is_evidence=false`、`used_as=context_only`、`requires_evidence_recheck=true`；
4. 该区块插入在当前问题标记之前，Agent 的当前请求提取、直接回答路由和历史解析仍只看到真实当前问题；
5. Worker 在任务结果中写入内容无关的 `memory_integration` 审计摘要（`memory_id`、版本、状态、来源计数、内容哈希、警告和失败原因），但不把它放入 `evidence`；
6. 数据库缺失、路径被拒绝、schema/来源数据库不兼容或读取异常时，Memory 明确降级为 `status=degraded` 并记录原因码，同时继续任务，不回退到其他数据库，不在召回阶段创建新数据库。

显式候选写入和审核通过同一适配层提供：`submit_runtime_memory_candidate` 只创建 `candidate`，不会自动准入；`list_runtime_memory_review_queue` 返回 `pending_human_review` 的 Memory 侧队列视图；`decide_runtime_memory_candidate` 要求显式 actor、decision 和 reason。当前该队列**没有**写入统一 Review Store，也没有 Studio 页面或 MCP 管理端点；受限 REST 管理入口见 6.2。

REST `/v1/chat` 与 `/v1/chat/batch` 已增加可选 `project_id` 字段，并传入 Worker 输入；不带 `project_id` 时只召回用户级和当前会话级 Memory，不会猜测或虚构项目归属。

### 6.2 Opt-in REST 管理入口

`agent/api.py` 提供以下受限路由。它们复用现有认证中间件，始终使用认证结果中的 `identity.user_id` 作为 owner，不允许请求体伪造 `user_id` 或 `actor`；管理员也不会自动获得跨用户 Memory 读取权。请求模型禁止未知字段。

| 方法 | 路径 | 用途 | 关键边界 |
| --- | --- | --- | --- |
| `GET` | `/v1/memory/status` | 查看 opt-in Memory 是否启用、可用或降级 | 返回 `disabled` / `available` / `degraded`、原因码和 `memory_is_evidence=false`；不返回数据库路径，不创建数据库 |
| `POST` | `/v1/memory/candidates` | 显式提交候选记忆 | 新建项只能是 `candidate`，`scientific_validity_status` 固定从 `not_verified` 开始；不会自动准入。仅当 Memory 已启用且配置路径不存在时，此显式写入可创建隔离数据库 |
| `GET` | `/v1/memory/review-queue` | 查看当前调用者的 Memory 侧待审核队列 | 只返回 `candidate`；标记 `queue_status=pending_human_review` 与 `review_store_linked=false`，不伪造统一 Review Store 记录 |
| `POST` | `/v1/memory/candidates/{memory_id}/decision` | 显式接受、拒绝或标记待人工复核 | `decision` 仅允许 `accepted` / `rejected` / `contested`；`reason` 必填，`actor` 取自认证身份；无来源候选不能 `accepted` 或 `contested` |
| `GET` | `/v1/memory/recall` | 只读预览当前调用者可召回的 Context Pack | 只召回未过期的 `accepted` / `contested`；项目与用户范围先过滤再检索；每项标记 `used_as=context_only` 与 `requires_evidence_recheck=true`，`memory_is_evidence=false` |

状态、审核队列、审核决策和召回预览不会创建或初始化数据库。已有空文件、外部 SQLite、schema 不匹配或不可读文件均 fail-closed，不静默建表，也不回退到其他数据库。响应经过现有 secret redaction，且不会暴露 Memory 数据库的绝对路径。

错误契约：`400` 表示服务层输入或审核理由错误；`404 memory_not_found` 表示条目不存在或不属于当前调用者；`409 memory_disabled` 表示未启用，`409` 也用于 `source_required` 等生命周期门禁；`422` 表示请求 Schema 错误，包括尝试提交未知的 `user_id` / `actor` 字段；`503` 表示配置、空库、外部库、schema 或存储暂不可用。

当前 REST 入口只覆盖状态、候选提交、Memory 侧审核队列、初次审核决策和只读召回预览；尚未提供修订、替代、撤销、历史列表等完整 CRUD 路由，也没有 Memory MCP 或 Studio Memory 页面。

## 7. 轻量技术实现（Opt-in 初版）

初版已按下面的方案实现，不引入向量数据库、图数据库、额外服务或新依赖：

| 能力 | 当前实现 | 说明 |
| --- | --- | --- |
| 权威存储 | SQLite + WAL | 事务、版本、状态和审计事件；要求显式文件路径，拒绝 `:memory:` 和已有非 Memory 表结构的数据库 |
| 结构化检索 | SQL | 按 owner user、scope、project/session、memory type、status 和有效期过滤 |
| 关键词检索 | SQLite FTS5 | 中文字符插入空格后做确定性 token 检索；尚未引入语义向量 |
| 向量检索 | 暂缓 | 需先出现可复现召回瓶颈并有独立评估，不在初版中猜测需求 |
| 关系存储 | 关系表 | 保存 `conflicts_with`、`supersedes`、`superseded_by`；不引入图数据库 |
| 证据与产物 | `source_refs` | 引用 Trace / Artifact / ELN / 文献 / 工具 ID；不在 Memory 中复制大文件和权威数据库内容 |

初版数据表与用途：

- `memory_meta`：Store schema 版本；发现旧版本或不匹配版本时 fail-closed；
- `memory_items`：当前版本指针与对象身份；
- `memory_revisions`：不可变内容版本；
- `memory_sources`：来源引用和定位信息；
- `memory_relations`：冲突、替代、支持与项目关联；
- `memory_events`：创建、来源合并、准入、冲突、替代和撤销审计；
- `memory_fts`：仅索引当前 `accepted` / `contested` 版本，撤销或过期后不进入默认召回。

身份隔离覆盖 `user`、`project` 和 `session`，所有读取均按 `owner_user_id` 过滤。当前初版尚未实现多用户共享项目和成员 ACL；`project` scope 仍归属于创建它的用户。管理员访问、租户级权限和跨项目显式授权需要在接入运行链之前补齐。

## 8. 与现有模块的关系

| 现有模块 | 与 Memory Service 的关系 |
| --- | --- |
| Worker / Agent run path | 默认关闭；启用后由 Worker 在 Agent 运行前装载 Context Pack，并记录内容无关的集成摘要；Agent 不直接操作底层记忆表 |
| Job Store | 提供任务状态和 Job ID 引用，不转换成长期记忆 |
| Trace / Artifact | 作为来源证据；Memory 保存引用和摘要，不替代原始证据 |
| Review / Revision | 复用审核机制处理候选准入、争议和替代；审核记录不可覆盖 |
| ELN | 实验事实的权威来源；Memory 只做项目级索引和引用 |
| 文献 / 材料数据库 | 提供外部或本地结构化证据；自动摘要不能直接变成事实 |
| Access Control | 在提取、写入、检索、装载和删除各环节执行范围控制 |

## 9. 第一版验收场景

以下状态区分 Memory Service 测试与默认关闭的 Worker 集成测试；不等同于 Studio 完整记忆体验或生产上线验收：

| 编号 | 场景 | 预期结果 | 当前状态 |
| --- | --- | --- | --- |
| MEM-AC-01 | 用户确认项目研究目标，再开启新会话 | 新会话能在项目范围内召回目标，并显示来源和版本 | isolated_test_passed |
| MEM-AC-02 | 用户更改研究方向 | 新目标生效，旧目标保留并被 `superseded_by` 关联，不静默覆盖 | isolated_test_passed；多路冲突需顺序 supersede |
| MEM-AC-03 | 两篇论文对同一参数给出不同数值 | 两条记忆均保留来源并标记冲突，不合并为确定事实 | isolated_test_passed |
| MEM-AC-04 | 只有模型总结，没有原始证据 | 最多保留候选，不自动成为 `accepted` 或 `verified` 科学事实 | isolated_test_passed |
| MEM-AC-05 | 用户撤销某条记忆 | 按权限撤销并从默认召回中排除，审计保留撤销状态 | isolated_test_passed |
| MEM-AC-06 | 两个项目研究同一种材料 | 项目 A 的目标、假设和规则不会出现在项目 B 的 Context Pack | isolated_test_passed |
| MEM-AC-07 | 记忆引用的历史 Trace 对应旧模型版本 | 召回时提示版本已变化，要求重新核验关键结论 | pending；当前仅统一返回 `requires_evidence_recheck=true`，未做源版本差异检测 |
| MEM-AC-08 | 不同用户或项目并发读写 | 检索、写入、冲突合并和删除均不能跨权限边界 | partial；owner 隔离和 SQLite 事务已测，多用户项目 ACL/高并发压力未测 |
| MEM-AC-09 | 写入重复候选 | 去重后保留合并来源，不产生互相矛盾的活动副本 | isolated_test_passed；按完整 subject/predicate/object 去重，不完整身份按内容区分 |
| MEM-AC-10 | Context Pack 超出预算 | 按明确规则截断并报告省略项，不偷偷装入无限历史 | isolated_test_passed |
| MEM-AC-11 | Memory 未启用 | 不打开/创建数据库，不修改 Agent 提示词和默认结果 | runtime_integration_test_passed |
| MEM-AC-12 | 启用 Memory 且数据库缺失或为外部 SQLite | 明确降级，不创建新库、不回退、不进入 Evidence | runtime_integration_test_passed |
| MEM-AC-13 | 启用 Memory、候选尚未审核 | 候选不召回；显式审核后才进入上下文，仍标记 `context_only` | runtime_integration_test_passed |
| MEM-AC-14 | Project A / B 或不同用户、会话检索 | 不跨项目、用户或会话泄漏；省略 `project_id` 时不猜测项目 | runtime_integration_test_passed |
| MEM-AC-15 | 通过受鉴权 REST 提交、审核并召回 Memory | 伪造 `user_id`/`actor` 被 422 拒绝；跨用户无法查看或审核；跨项目不召回；空库/外部库不初始化；响应不含数据库路径 | rest_api_test_passed |

## 10. 记忆模块怎么演示

Memory Service、默认关闭的 Worker 集成和受限 REST 管理入口已经可以通过 CLI、REST 和测试演示；Studio 尚无 Memory 页面，也没有 Memory MCP 端点或完整 CRUD/历史接口。因此不能把 Studio 中的 `TaskContext`、Job、Trace 或历史聊天记录描述成生产长期记忆。REST 演示步骤见 [Studio 与命令行演示手册](STUDIO_AND_CLI_DEMO_GUIDE.md)。

演示默认在临时目录创建独立 SQLite 数据库，不使用向量数据库，也不让 LLM 自动总结全部对话。脚本显式提交候选记忆，再演示“来源准入 → 跨会话召回 → 冲突/替代 → 权限隔离 → 重复来源合并 → 撤销审计 → opt-in Worker 上下文与审核队列”。

```bash
# 默认使用临时隔离数据库，运行 6 个确定性场景
python scripts/demo_memory.py

# 输出机器可读结果
python scripts/demo_memory.py --json

# 指定一个新的隔离数据库文件；不要指向 Job、ELN、RAG 或生产数据库
python scripts/demo_memory.py --db /tmp/mat-ai-memory-demo.sqlite3 --json

# 运行 Memory Service 与 opt-in 集成专项测试
python -m pytest -q \
  agent/tests/test_agent_memory.py \
  agent/tests/test_agent_memory_integration.py
```

| 演示编号 | 演示动作 | 必须展示的结果 |
| --- | --- | --- |
| MEM-DEMO-01 | 用户确认“LLZO 项目统一采用实验测定的晶格参数”，开启新会话后检索该规则 | 作为 Procedural Memory 召回；显示项目范围、版本、用户确认来源和 `source_refs`；`demo_memory.py` 已覆盖 |
| MEM-DEMO-02 | 两条文献对同一带隙给出不同数值 | 两条记录保留各自来源并进入 `contested`，不生成一个被合并的确定数值；显式 `supersede` 后才能选择其一；`demo_memory.py` 已覆盖 |
| MEM-DEMO-03 | 用户把项目目标从旧方向改为新方向 | 新版本生效，旧版本保留并标记 `superseded_by`，历史可查；由 `revise` / `supersede` 测试覆盖 |
| MEM-DEMO-04 | 只提供一段无原始证据的模型总结 | 最多成为 `candidate` 或 `rejected`，不得直接成为 `accepted` 或 `verified` 科学事实；`demo_memory.py` 已覆盖 |
| MEM-DEMO-05 | 在项目 B 查询项目 A 的目标，或撤销项目 A 的一条记忆 | 项目 B 不能召回；撤销后默认召回不再返回，但保留撤销审计；`demo_memory.py` 与专项测试已覆盖 |
| MEM-DEMO-06 | 召回的参数来自旧模型或旧数据版本 | 目标要求 Context Pack 明确提示版本已变化；当前仅返回 `requires_evidence_recheck=true`，源版本差异检测尚未实现 |
| MEM-DEMO-07 | 显式启用隔离 Memory、提交候选并审核，再由 Worker 装载上下文 | 候选审核前不召回；审核后 Context Pack 以 `context_only` 注入；不进入 Evidence；`demo_memory.py` 与集成测试已覆盖 |

演示界面可以很简单：左侧显示一条 `MemoryItem` 的生命周期和来源，右侧显示装入 Agent 的 `Context Pack`，再单独显示任务结果中的 `memory_integration` 摘要。摘要至少显示 `memory_id`、版本、状态、来源、是否为 `context_only`，以及 Memory 是否被重新当作 Evidence（必须为否）。

当前 CLI 演示已经展示：`memory_id`、版本、状态、来源、是否 `context_only`、候选/审核状态及隔离边界。如果只在提示词里假装“我记得”，没有可检查的存储、版本、来源和隔离结果，就不是 Memory 功能演示。

## 11. 实施状态与后续顺序

1. **已完成（Service 初版）**：`MemoryItem`、状态机、来源 Schema、SQLite/FTS5 Store、显式候选提交、人工准入、审核列表、按 scope 召回、有界 Context Pack、冲突保留、顺序替代、修订历史、撤销和有效期检查。
2. **已完成（Opt-in Worker 与 REST 管理入口）**：默认关闭；显式隔离库启用；召回内容只进入上下文区块；失败明确降级；内容无关审计写入任务结果；REST 对话可传可选 `project_id`；新增受鉴权、按当前 `user_id` 隔离的 Memory 状态、候选提交、审核队列、审核决策和只读召回预览路由。
3. **已完成（测试）**：`agent/tests/test_agent_memory.py` 与 `agent/tests/test_agent_memory_integration.py` 覆盖 Service、隔离、冲突、版本、预算、默认关闭、项目/用户/会话隔离、候选审核、降级、Evidence 边界以及 REST 鉴权、防伪造归属和失败关闭；`scripts/demo_memory.py` 可复现 6 个演示场景。
4. **待做**：Studio Memory 视图、Memory MCP 管理端点、REST 的修订/替代/撤销/历史接口、自动候选提取策略、将 Memory 审核候选映射到统一 Review Store，以及把召回摘要写入正式持久化 Trace。
5. **待做**：模型/数据源版本差异检测、多用户项目成员 ACL、敏感级别权限策略、并发压力测试和回退演练。
6. **待做**：在独立评估确认关键词召回瓶颈后，再评估是否引入向量检索。

当前初版不训练模型、不新增向量数据库依赖、不连接或修改生产服务、生产配置和现有运行数据库。

## 12. 当前代码与边界

| 文件 | 当前职责 |
| --- | --- |
| `agent/memory/contracts.py` | Schema 版本、状态/类型/scope 常量、来源和输入校验 |
| `agent/memory/store.py` | 显式文件路径的 SQLite/WAL/FTS5 持久层、事务、版本/来源/关系/事件表和外部数据库拒绝 |
| `agent/memory/service.py` | 候选提交、准入、审核列表、召回、修订、冲突替代、撤销和有界 Context Pack |
| `agent/memory/runtime.py` | 默认关闭的 opt-in 配置、隔离路径检查、路径无关状态、Context Pack 装载/渲染与只读预览、显式候选与审核队列适配、降级原因码 |
| `agent/memory/__init__.py` | 对调用方导出 `MemoryService`、`MemorySource`、错误类型和 schema 常量 |
| `agent/worker.py` | 在 `_agent_prompt` 中调用 opt-in Memory 适配器，并把内容无关摘要附到任务结果 |
| `agent/api.py` | 对话和批量对话请求可选接收安全的 `project_id` 并传给 Worker；提供受鉴权、按认证用户隔离的 opt-in Memory 管理路由 |
| `scripts/demo_memory.py` | 临时或显式隔离数据库的确定性 CLI 演示（含 opt-in Worker 上下文与审核队列） |
| `agent/tests/test_agent_memory.py` | 契约、隔离、冲突、版本、预算和错误边界测试 |
| `agent/tests/test_agent_memory_integration.py` | 默认关闭、上下文注入、隔离、候选门禁、降级、Evidence 边界、API `project_id` 及 Memory REST 鉴权/审核/召回/失败关闭测试 |

接口边界：Memory 已提供受鉴权的 opt-in REST 管理入口，但没有 MCP Tool、Studio 页面、完整 CRUD/历史接口或后台候选抽取任务；Worker 只在显式环境下启用上下文装载。`recall()` 返回项统一标记 `used_as=context_only` 和 `requires_evidence_recheck=true`，且 Memory 永远不进入工具 Evidence。候选审核当前是 Memory 侧队列视图，未伪装成统一 Review Store 记录。
