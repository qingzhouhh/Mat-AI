# WP8.1.0 实施计划与计划合理性评估

- 生成时间：`2026-12-29T08:02:47Z`
- 评估对象：`mat-ai-change-codex-wp8-wp12.md`
- 参考基线：`docs/audit/wp8_0_baseline_20261229T072837Z/` 与 `docs/release/stage20/wp8/`

## 1. 总体判断

`mat-ai-change-codex-wp8-wp12.md` 的总体方向合理，适合按阶段执行。它把 Research Agent 产品化、科学验证、算法优化、发布候选和生产发布拆成 WP8–WP12，并设置人工门禁，符合当前项目“单 Agent Orchestrator、Deterministic first、缺少证据时显式降级、科学验证与生产发布分离”的边界。

但这份计划不应一次性全部实施。当前正确边界是：

```text
WP8.0：已完成
G0：本次用户指令仅确认进入 WP8.1.0 只读审计
WP8.1.0：本轮完成
G1：待人工确认
WP8.1.1：尚未开始
WP9–WP12：尚未开始
```

不得因为 WP8.1.0 完成而自动进入 WP8.1.1、环境恢复、模型加载、数据下载或 Git 操作。

## 2. 计划合理性评估

### 2.1 合理的部分

| 计划设计 | 判断 |
| --- | --- |
| 保持单 Agent Orchestrator，不新增 Multi-Agent | 合理，避免编排复杂度掩盖工具和数据问题 |
| Deterministic first，科学计算不交给 LLM 猜测 | 合理，符合仓库 `AGENTS.md` 和现有工具契约 |
| 把模型下载、文件存在、加载、推理、物理一致性和生产授权分开判断 | 合理，能避免把权重落盘误报为可用 |
| WP9 独立人工真值 Holdout 与历史 MatCurvs Holdout 隔离 | 合理，避免污染已消耗评测集 |
| WP10 优化结果先进入 Candidate，不直接替换生产模型 | 合理，保留基线、比较和回滚能力 |
| WP11 Release Candidate 与 WP12 正式发布分离 | 合理，工程验收不能替代生产审批 |
| MP、JARVIS、Starrydata2 未获授权前保持 fail-closed | 合理，符合当前数据治理边界 |
| MLIP 作为可选能力，不阻塞核心 Agent Demo | 合理，优先保证文献、曲线、材料查询等主流程 |

### 2.2 实施时必须收紧的地方

1. **阶段范围过大**：WP8–WP12 涉及前端、工作流、模型、科学评测和发布，不能在一个工作轮次里一次完成。必须按 G0–G11 逐项确认。
2. **旧、新门禁编号存在差异**：`WP8_EXECUTION_PLAN.md` 是 WP8.0 历史产物，其中使用了 WP8.1–WP8.4 和 G3–G5 的旧划分；当前 `mat-ai-change-codex-wp8-wp12.md` 使用 WP8.1–WP8.6 和 G0–G11。后续应把新计划作为 WP8 之后的工作基线，并保留旧报告作为历史证据，不能覆盖或删除旧报告。
3. **RAG 的事实需要更新**：旧报告曾将 RAG 视为可选模型缺失。本轮确认两个权重实际位于 `/root/autodl-tmp/local-llama/models`，问题是 Manifest、`config.json` 和仓库 `models` 软链接不一致，不应继续写成“未下载”。
4. **MLIP 的事实需要分层**：权重 `models/mlip/mace-mp-0b3-medium.model` 已存在，SHA-256 与计划记录一致；但它不在 Manifest/Registry，Agent CUDA 环境也没有 `mace-torch`，不能写成“MLIP 已接入”。`models/mlip/...` 的实际目标位于 `/root/for_SICCAS/local-llama/models`。
5. **服务未运行不等于入口缺失**：FastAPI 入口、启动脚本和两个 profile 的环境检查都正常；当前不可用的直接原因是服务栈未启动。后续验证必须区分“代码入口存在”“服务已启动”“`/ready` 通过”。
6. **环境恢复需要单独授权**：启动 API、Worker、MCP HTTP、llama-server、OCR 和 Plottracer 会改变进程、端口、Socket 和 GPU 状态；`WP8.1.1` 的界面开发也不能默认等同于恢复生产式服务栈。
7. **旧环境差异仍未关闭**：Agent CUDA 中 `sse-starlette==3.7.1` 与锁文件 `3.0.2` 不一致，且启用 `system-site-packages`。本阶段不修复，后续必须进入受控环境治理。

## 3. 本轮 WP8.1.0 实施范围

本轮只做了以下只读工作：

- 读取计划、`AGENTS.md`、WP8.0 审计和当前仓库代码；
- 检查 Git HEAD、分支、未提交修改、未跟踪文件和暂存区；
- 检查 Python 环境、四份锁文件、FastAPI 入口、`/ready`/`/version`、启动脚本、Worker、MCP 和端口；
- 检查 `config.json`、Manifest、`models` 软链接、Registry、Literature MCP 和 MLIP Service；
- 核对 RAG 权重、语义索引、MLIP 权重及 MLIP SHA-256；
- 生成 4 份 Markdown 报告和 1 份验收 JSON；
- 运行相关回归测试和只读资产检查。

本轮明确没有做：

- 没有修改业务源码、配置、Manifest、软链接、模型或数据库；
- 没有创建、删除或重建虚拟环境；
- 没有安装、升级或卸载依赖；
- 没有下载模型或数据；
- 没有启动、停止或重启任何服务；
- 没有加载模型或执行推理、GPU 压测、训练或 Holdout；
- 没有创建正式 Release Manifest；
- 没有执行 Git add、commit、push、merge、rebase、reset、checkout、clean、stash 或 tag。

## 4. WP8.1.1 建议实施步骤（待 G1、G2 批准）

### 4.1 先做只读设计

批准 G1 后，先不启动服务。检查以下现有实现：

```text
agent/api.py
agent/job_store.py
agent/artifacts.py
agent/trace_store.py
agent/review_store.py
agent/review_revision.py
web/studio.html
web/assets/mat-ai-*.js
deploy/mcp_registry.json
```

梳理现有 Job、Artifact、Trace、Review 的主键、状态字段、分页和权限边界，形成统一 Workbench 只读聚合方案。

### 4.2 形成可审查的接口设计

计划中的建议接口是：

```http
GET /v1/jobs/{job_id}/workbench
```

设计时必须满足：

- 只读聚合，不改变 Job 生命周期；
- 保持旧 Job、Artifact、Trace、Review 接口兼容；
- Job、Trace、Artifact 使用稳定 ID；
- 明确超时、失败、降级和 `needs_review` 的展示字段；
- 不将模型文件存在、质量分或规则自检分写成科学准确率；
- `local` 和 `public` 共用同一业务路由和错误协议，不一致性检查必须通过。

### 4.3 等待 G2 再写代码

G2 批准前不新增接口或前端代码。G2 批准后按最小改动实施：

1. 在共享 API 层增加只读 Workbench 聚合端点；
2. 将现有 `/studio` 扩展为任务、Job、Artifact、Trace、Review、模型状态和数据源状态的统一视图；
3. 复用现有数据库和 store，不引入新的状态源；
4. 为降级、超时、缺失产物、人工修订和权限边界增加自动化测试；
5. 运行 API 一致性、安全扫描、相关 pytest 和 `git diff --check`；
6. 输出独立阶段报告，停在下一门禁。

## 5. WP8.2 路径统一的工作包（待 G3）

WP8.2.1 不建议直接复制权重或随意修改软链接。建议的工作顺序是：

1. 定义唯一的模型资产根目录解析规则，支持多个已批准根目录或 profile 映射；
2. 让 `verify_model_assets.py`、`ModelRegistry` 和 Literature MCP 共享同一解析入口；
3. 在 Manifest 中补齐 RAG 文件大小和 SHA-256，确认来源与许可证据；
4. 单独设计 MLIP 的资产登记、依赖环境、固定结构推理和物理一致性测试；
5. 修改前保存当前路径和文件指纹，修改后执行回归、清单校验和回滚演练。

具体采用“配置映射”“批准后的软链接调整”还是“受控模型目录迁移”，应由用户在 G3 前决定。本轮只记录差异，不代为选择。

## 6. 风险与回滚

| 风险 | 当前处理 | 后续要求 |
| --- | --- | --- |
| 误把文件存在当作模型可用 | 报告明确分层：文件存在、契约、加载、推理、科学准确度分别记录 | WP8.4、WP9 分别补证据 |
| 直接修改共享 Agent CUDA 环境 | 本轮禁止修改 | 后续在隔离环境中验证，保留现有环境快照和回滚方案 |
| 改动模型软链接导致 Chat/视觉/MLIP 解析失败 | 本轮不修改 | 变更前记录实际目标和文件指纹；先测试全部解析路径 |
| 直接启动服务造成端口、Socket、GPU 状态变化 | 本轮只读 | 单独授权；启动前记录进程和端口快照，启动后验证 `/ready` |
| 旧、新阶段报告互相覆盖 | 本轮新建独立时间戳目录 | 历史报告只读保留，新报告引用历史报告 |
| 把 WP8.1.0 完成误判为 WP8 或发布完成 | 验收 JSON 保持 WP8.1、WP8、`release_ready` 为 false | 每个门禁完成后单独更新状态 |

回滚原则：本轮没有改变运行环境，无运行回滚动作；后续若修改配置或路径，先保留原始文件 SHA-256，使用可逆变更和独立验证记录，不以 `git reset` 或删除环境作为回滚方式。

## 7. 本阶段验收清单

- [x] Agent API 不可用的真实原因已说明。
- [x] FastAPI、启动器、依赖环境和入口关系已定位。
- [x] RAG 两个模型的实际路径、文件体积和配置解析状态已确认。
- [x] Manifest、`models` 软链接和 `config.json` 的冲突已确认。
- [x] MLIP 权重实际路径已确认，SHA-256 与计划记录一致。
- [x] 环境、锁文件、服务、端口、Socket 和历史证据已区分。
- [x] 未修改环境、配置、软链接、模型、数据库、服务或历史验收报告。
- [x] 未执行 Git 提交、推送、合并或任何破坏性 Git 操作。
- [x] 输出 WP8.1.0 要求的 5 个文件。

## 8. 暂停点

当前状态：

```text
stage_status = wp8_1_0_audit_complete
implementation_status = read_only_audit_only
acceptance_status = verified_for_wp8_1_0
wp8_1_complete = false
wp8_complete = false
release_ready = false
next_stage = WP8.1.1 (pending G1)
approval_required = G1
```

等待人工确认后再进入下一阶段。
