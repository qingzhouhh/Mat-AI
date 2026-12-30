# Mat-AI 架构基线

生成时间：`2026-12-30T01:21:25Z`

## 六层架构

| 层 | 现有实现 | 状态 |
| --- | --- | --- |
| 用户交互 | FastAPI、SSE、Studio、Chat、Research Workbench | 本地历史验收；缺 live 浏览器 E2E |
| Agent 编排 | Core、agent_service、planning/routing/execution/verification、Job/Worker | 主体存在；需收敛唯一入口 |
| 工具与计算 | 7 MCP Server / 44 Tool、分析器、OCR/Plottracer、ELN | STDIO 基础存在；HTTP/live 未验收 |
| 模型 | ModelServingRuntime、runtime/model_registry、model_bindings、Manifest | 有运行基础；缺统一科学准入与生产批准 |
| 数据与知识 | materials_data_service、matcurvs_patch/data_governance、本地数据库 | 有访问策略和局部注册工具；缺跨项目统一语义 |
| 治理与验证 | Quality Contract、Trace、Review、审计、Blocker Matrix | G7/G9、Release Manifest、真实回滚未完成 |

库存扫描：145 个测试文件、1306 个测试函数定义、46 个 API 路由装饰器。

## 主要运行路径

```text
Studio / Chat / REST
  -> FastAPI 鉴权与校验
  -> SQLite Job Store
  -> cpu / model / vision / gpu Worker
  -> Agent Core + Router + Tool Registry
  -> MCP 工具 / 模型 / 数据 / 科学计算
  -> Trace + Artifact + Review/Revision
```

外部 Codex/MCP 路径直接访问 7 个 Server / 44 个 Tool，不经过 Job、Trace、Review 或 Mat-AI Agent。需要完整科研任务链路时应通过 `/v1/chat`。

## 核心原则对齐

- 单 Agent Orchestrator：方向一致，但传统 Core 与新增编排组件仍需收敛。
- 模型/工具解耦：基本一致，需补齐统一 Trace ID 与模型准入字段。
- 确定性优先：结构、公式、单位、文件和数据库入口已存在；需持续验证 LLM 不绕过 Guard。
- 科学结果可追溯：Trace/Artifact/Review 已实现；跨工具 Trace 和数据注册中心待补。
- 工程有效不等于科学有效：已通过状态字段和审计保持分离。

## 目标架构补齐项

1. 统一 Material / Structure / Evidence / Permission Registry，复用 `matcurvs_patch/data_governance`、`materials_data_service` 和 `runtime/model_registry`，不重复造表。
2. 收敛单一 Agent 运行入口；明确 Plan → Tool → Execute → Verify → Compose。
3. 统一质量状态在工具、模型、Agent 和 Review 之间传播。
4. 所有 MCP 调用携带或生成可关联 Trace ID。
5. 模型与服务准入使用统一状态机，禁止用一个“已验证”字段覆盖多个层级。
