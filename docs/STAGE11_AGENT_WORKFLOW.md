# Stage 11：单 Agent 科研任务工作流

Stage 11 把已有工具、任务路由、计划校验、执行器、Verifier 和 Trace 串成一条可回放的科研任务链路。它不增加第二个 Agent，也不让 Agent 自动训练或淘汰模型。

## 1. 执行链路

```text
固定任务输入
  -> TaskRouter（显式 task_type 优先）
  -> CaseExecutionPlan
  -> ToolExecutor（超时、有限重试、降级信息）
  -> 材料数据 / 模型 / 计算 / 文献 / 治理工具
  -> AgentTaskVerifier
  -> TraceBundle
  -> 任务级验收报告
```

实际代码入口：

| 文件 | 作用 |
| --- | --- |
| `agent/workflows/research_tasks.py` | 按通用 `task_type` 与结构化输入执行固定任务，不按 `case_id` 写特例 |
| `agent/workflows/verifier.py` | 检查工具执行、空结果、来源、单位、冲突、降级、引用与复核状态 |
| `agent/workflows/trace_bundle.py` | 汇总任务计划、工具调用、证据、引用、验证和最终状态 |
| `agent/workflows/task_acceptance.py` | 执行固定 30 条评估集并生成补充验收报告 |
| `agent/spectrum_templates.py` | 生成带明确标注的 XRD、XPS、EELS 示意图模板 |
| `scripts/run_stage11_task_acceptance.py` | 命令行入口 |

## 2. 支持的任务类型

| 任务类型 | 本地可执行内容 | 缺少条件时的处理 |
| --- | --- | --- |
| `literature_search` | 本地静态文献检索 | 在线检索需要显式允许联网 |
| `pdf_parse` | 上传论文后解析、定位图和提取配方草稿 | 缺少真实 PDF 时 `blocked_requires_input` |
| `knowledge_qa` | 本地文献证据检索 | 空结果由 Verifier 判为 `needs_review` |
| `material_structure` | 化学式解析、结构检查、CIF 读取 | 缺公式或结构文件时明确阻断 |
| `material_property` | 本地 BandGap 模型预测；在线 Materials Project 查询 | 默认不联网；无 API Key 时不发请求 |
| `curve_extraction` | 有图像或 PDF 时调用现有提取链路 | 缺附件时不生成占位曲线 |
| `xrd_analysis` | 理想 XRD、本地候选物相筛查、XRD 图像峰位 | 缺输入或图像时明确阻断 |
| `spectrum_analysis` | 谱图曲线提取、曲线文件计算、示意图模板 | 示意图与实测数据严格分开 |
| `data_governance` | 只读检查 Manifest、哈希、许可、切分隔离和外部 Registry | 未确认许可保持 `needs_review` |
| `eln` | 显式确认后的实验记录或审批 | 默认 `blocked_requires_confirmation` |

## 3. 执行状态

| 状态 | 含义 |
| --- | --- |
| `executed_verified` | 所需工具真实执行，Verifier 未发现缺失工具、错误、空结果、来源、单位或冲突问题 |
| `executed_needs_review` | 工具已执行，但结果明确需要人工或领域复核，例如候选物相唯一性或未确认许可 |
| `executed_degraded` | 工具返回降级或 fallback，结果保留但附带降级原因 |
| `blocked_requires_input` | 缺少文件、查询条件或结构化字段，未执行替代伪造 |
| `blocked_requires_live_dataset` | 需要联网、API Key 或未提供的实时数据源 |
| `blocked_requires_confirmation` | 写操作没有显式人工确认 |
| `failed` | 执行或验证失败，需要定位代码或环境问题 |

`blocked_*` 不计入已验证任务，也不代表工具失败。`executed_verified` 只表示工程验证通过，不替代领域专家判断。

## 4. 运行 30 条任务验收

默认离线、默认禁止 ELN 写入：

```bash
PY=/root/autodl-tmp/local-llama/venv/bin/python

"$PY" scripts/run_stage11_task_acceptance.py --json
```

只输出摘要：

```bash
"$PY" scripts/run_stage11_task_acceptance.py
```

脚本只读取 `configs/evaluation/research_tasks.v1.json`，不修改其中的 `not_run` 原始记录，也不覆盖已有 Stage 11 归档报告。新增结果写入：

```text
data/reports/stage11/stage11_research_task_execution.json
data/reports/stage11/stage11_research_task_execution.md
```

常用参数：

| 参数 | 行为 |
| --- | --- |
| `--include-online` | 允许调用在线工具；Materials Project 仍需有效 `MATERIALS_PROJECT_API_KEY` |
| `--allow-confirmed-writes` | 仅放行输入中含 `confirmed=true` 的 ELN 写操作；标准验收不使用 |
| `--require-verified` | 只有 30 条全部为 `executed_verified` 时返回 0 |
| `--json` | 输出完整机器可读报告 |

当前本机默认离线结果以 `stage11_research_task_execution.json` 为准：30 条中 14 条真实执行，其中 12 条 `executed_verified`、2 条 `executed_needs_review`；16 条因缺少附件、在线权限、API Key 或输入字段被受控阻断，失败数为 0。

## 5. Verifier 与 Trace

Verifier 会检查：

- 必选工具是否执行；
- 工具是否报错、返回空结果或进入降级；
- 结果是否有来源；
- 数值单位是否可用；
- 同一材料与属性的结构化数值是否冲突；
- 回答存在时是否提供可定位引用；
- 是否需要人工复核。

每条任务都会形成 `mat-ai/trace-bundle/v1`，包含以下字段：

```text
task_id, trace_id, user_intent, task_plan, tool_calls, model_calls,
input_artifacts, output_artifacts, evidence, citations, verification,
errors, fallback_attempts, final_status
```

阻断任务同样保留 `task_plan` 和 `verification`，不会生成空工具调用来伪装成功。

## 6. Python 调用

```python
from agent.workflows import ResearchTaskRunner

runner = ResearchTaskRunner(
    ".",  # 项目根目录
    output_dir="data/reports/stage11",
    include_online=False,
    allow_confirmed_writes=False,
)

result = runner.run_case({
    "case_id": "local_si_demo",
    "task_type": "material_structure",
    "expected_tools": ["parse_composition", "analyze_structure"],
    "input": {
        "question": "解析 Si 的组成",
        "formula": "Si",
    },
})
```

测试时可通过 `tools={...}` 注入隔离函数，避免访问生产 ELN、在线 API 或真实模型目录。任务字段和输出结构不变。

## 7. 结果边界

- 本地文献检索只代表当前静态索引，不代表实时数据库。
- BandGap 输出是模型预测，不是实验带隙；当前模型误差说明见 [Stage 10 模型能力服务](STAGE10_MODEL_SERVICE.md)。
- XRD 模拟是理想粉末衍射；候选物相排序不能写成唯一物相鉴定。
- XRD、XPS、EELS 示意图只用于展示，文件与结果均标注 `illustrative_only`。
- 外部数据许可未确认时保持 `needs_review`；不执行下载、训练或生产暴露。
- 任务验收不修改 `config.json`、生产模型、生产服务、MatCurvs Train/Validation/Locked Holdout。
- `release_ready` 始终为 `false`；该阶段不创建正式 Release Manifest。
