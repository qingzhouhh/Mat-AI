# 阶段五：单 Agent 编排与工具体系

阶段五保留一个 `MaterialsAgent`，把原先集中在 `agent/core.py` 的规划、执行和证据验证拆成独立组件。外部仍通过同一套 REST、CLI、MCP 和 Python 接口使用，不增加多 Agent 进程。

## 1. 运行边界

```text
用户问题 / 文件 / 历史证据
        |
MaterialsAgent（兼容入口）
        |
Planner：语义理解，输出结构化计划，不执行工具
        |
Plan Validator：检查工具、参数、依赖、确认和风险
        |
PlannerRouter：选择计划步骤，解析前置结果引用
        |
ToolExecutor：统一超时、重试、结果外壳和 Trace
        |
Tool Registry / 41 个工具
        |
EvidenceVerifier：数值溯源与证据类别
        |
回答组织与产物
```

明确文件路径、单位、权限、写操作确认、超时和重试属于确定性边界。Planner 只负责语义选择和任务拆解，不能在计划中自行批准写操作。

## 2. 模块职责

| 模块 | 职责 |
| --- | --- |
| `agent/core.py` | 保留 `MaterialsAgent` 入口、旧私有方法签名和领域回答组织，内部委托给新组件 |
| `agent/planning/contracts.py` | `ExecutionPlan`、`PlanStep` 和 `PlanValidationResult` |
| `agent/planning/planner.py` | 调用计划模型，把旧单步决策或多步计划整理为统一结构 |
| `agent/planning/plan_validator.py` | 校验工具存在性、输入 Schema、前置步骤、依赖循环、人工确认和风险等级 |
| `agent/planning/references.py` | 解析 `$step_id.result.field` 形式的步骤结果引用 |
| `agent/routing/planner_router.py` | 组合 Planner 与 Validator，不维护自然语言关键词表 |
| `agent/execution/tool_executor.py` | 按工具策略执行、限时、重试并发出每次尝试事件 |
| `agent/execution/timeout_policy.py` | 同步工具调用的有界等待 |
| `agent/execution/retry_policy.py` | 最大尝试次数和可重试结果判断 |
| `agent/verification/evidence_verifier.py` | 数值溯源与证据类别判断 |
| `agent/verification/unit_validator.py` | 数量/单位字段的结构检查，不替代维度换算工具 |
| `agent/orchestration/runtime.py` | 组装上述组件，供 `MaterialsAgent` 使用 |

## 3. 结构化计划

Planner 接收用户问题和已有证据，输出 `ExecutionPlan`。旧接口中的 `tool / args / thought` 仍会被接收，并转换成单步计划。

```json
{
  "schema_version": "1.0",
  "task_id": "plan_xxx",
  "goal": "分析论文中的 XRD 曲线",
  "steps": [
    {
      "step_id": "step_1",
      "tool": "extract_pdf_document",
      "args": {"pdf_path": "paper.pdf"}
    },
    {
      "step_id": "step_2",
      "tool": "extract_pdf_figure_curves",
      "args": {
        "pdf_path": "$step_1.result.path",
        "panel_id": "p1"
      },
      "depends_on": ["step_1"]
    }
  ]
}
```

Planner 不能设置 `confirmed=true` 绕过写操作确认。多步计划中的前置结果由 `resolve_step_references()` 在执行该步骤前解析；引用不存在时保留原值，不猜测结果。执行下一条计划步骤前还会检查其直接依赖和参数引用的步骤结果：前置步骤未产生结果，或状态不是 `ok/degraded` 时，依赖步骤不会执行。

## 4. Plan Validator 检查项

`PlanValidator` 检查以下内容：

- 工具是否存在，`finish` 作为终止步骤单独处理。
- 参数是否为对象，并根据运行时 Schema 检查必填字段、类型和额外字段。
- 依赖步骤是否存在、是否在自身之前执行、是否存在循环。
- 工具声明的前置工具或前置步骤是否满足。
- 高风险或写操作是否需要人工确认。
- 是否使用保留参数名，以及参数中的 `$step_id` 引用是否指向已存在的步骤。

生产路径只对 Planner 实际选中的工具懒读取输入 Schema。这样不需要在启动时导入 41 个工具，也不会因为参数不合法而先执行工具再报错。

## 5. Tool Registry 与执行策略

注册表仍以 `deploy/mcp_registry.json` 为工具清单来源。每项工具在运行时都会生成完整契约：

| 字段 | 含义 |
| --- | --- |
| `tool_name`、`version`、`category`、`server` | 工具身份与来源 |
| `timeout_seconds` | 单次尝试等待上限 |
| `max_attempts`、`retry_policy` | 最大尝试次数、退避和可重试结果 |
| `read_only`、`idempotent` | 只读和幂等属性 |
| `risk_level`、`requires_confirmation`、`permissions` | 风险、确认和权限边界 |
| `input_schema`、`output_schema` | 运行时 MCP Schema（可用时） |

执行规则保持不变并补充了明确边界：

- 只读模型类工具按策略有限重试；输入错误、权限错误和识别失败不重试。
- 写操作只有工具声明幂等且调用方提供幂等键时才允许重放。
- 同步工具超过 `timeout_seconds` 后立即返回 `tool_timeout`，并按策略决定是否重试。Python 线程无法被安全强杀，超时线程会在后台结束；因此不能把超时当成副作用已取消。
- 工具结果统一经过 `normalize_tool_result()`，保留 `status / source / caveat / error / fallback / confidence / review_required / attempts / duration_ms`。

## 6. Evidence Verifier

`EvidenceVerifier` 保留原有数值溯源结果，并增加证据类别：

| 类别 | 含义 |
| --- | --- |
| `literature_fact` | 来自本地文献、在线文献或 PDF 文本的证据 |
| `image_extraction` | 图谱、图像、曲线或面板提取结果 |
| `model_prediction` | 性质模型、XRD 模拟或接口预测结果 |
| `deterministic_tool_result` | 公式、结构、数据库、校验等确定性工具结果 |
| `agent_inference` | 模型通用知识或无工具证据的回答 |
| `unknown_or_pending_review` | 错误、待复核或缺少来源的记录 |

返回结果同时给出 `category_counts`、`review_required_count`、`provenance_issues` 和 `unit_issues`。这些字段是规则检查结果，不证明工具结果或科学结论本身正确。类别判断也不会把缺少 `source` 的结果自动当成已验证事实。

## 7. Trace 工具链

每次工具尝试仍写入 `tool_invocations`。`GET /v1/traces/{trace_id}` 现在额外返回 `chain`：

- 按 `step_id` 汇总一次工具调用及其重试；
- 保留每步的工具名、版本、最终状态、总耗时、重试原因、回退和复核状态；
- 保留每次尝试的输入哈希、输出哈希和错误码。

原始输入和输出不直接写入 Trace 链，仍使用哈希、脱敏和长度限制。

## 8. 兼容性

- 仍只有一个 `MaterialsAgent`。
- `MaterialsAgent._call_tool()`、`_plan()`、`_verify()` 和带进度工具调用方法继续存在，内部委托给新组件。
- 每次 `MaterialsAgent.run()` 开始前清空上一轮的计划队列、步骤结果和活动步骤，避免复用同一实例时继承旧状态。
- REST、CLI、Worker、7 个 MCP Server 和 41 个工具的名称与调用方式不变。
- 已注册但未显式提供策略的自定义工具继续按单次只读兼容路径处理。
- 现有图型回答、PDF 回答、文献回答和确定性快路径保留；阶段五先拆控制面，不在同一批改动中重写全部领域回答。

## 9. 验证

```bash
PY=/path/to/project/.venv/bin/python

"$PY" -m compileall -q agent mcp_servers matcurvs_patch scripts
"$PY" -m pytest -q agent/tests/test_stage5_orchestration.py
"$PY" -m pytest -q agent/tests
"$PY" scripts/check_api_consistency.py --summary
```

阶段五验收结果：

| 项目 | 结果 |
| --- | --- |
| Agent 全量测试 | 874 passed，7 个既有依赖/CIF 警告 |
| 阶段五专项测试 | 19 passed |
| 工具契约 | 41 个工具均有版本、超时、重试、权限和风险字段 |
| API / MCP 兼容 | 既有工具契约、API 一致性和 MCP 输出 Schema 测试通过 |
| 新增业务副作用 | 无；写工具不会由 Planner 自行确认 |

`agent/core.py` 仍包含确定性的附件路由和领域回答组织。后续可以按同样方式继续迁移，但应保持回答字段、artifact 和外部接口不变，不把结构拆分与算法改动混在一起。
