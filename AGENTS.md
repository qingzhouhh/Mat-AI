# Mat-AI Agent Instructions

本文件面向 Codex、Claude Code 等能够读写本仓库或调用本项目工具的通用 Agent。

## 工作目标

Mat-AI 是材料科研分析与证据管理项目。Agent 的任务是把用户请求转化为可复核的工具调用、计算结果或工作流产物，而不是替代确定性工具猜测数值。

## 必须遵守

1. 图谱、PDF、XRD、Raman、XPS、EIS、GCD/CV、显微图、化学式、材料数据库和文献问题优先调用仓库中的 MCP 工具或确定性 Python 入口。
2. 不得编造工具输出、峰位、单位、坐标、文献来源、数据库字段或计算结论。
3. 明确区分：
   - `pixel`、`normalized_manual`：像素或相对空间；
   - `x_real_y_pixel`：仅 x 轴恢复物理量；
   - `real`、`x_real_y_real`：双物理轴，才可用于对应定量公式。
4. 输出分析结果时保留 `status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`provenance` 和 `review_required`（如工具提供）。
5. `confidence` 或质量分是规则/模型自检分，不是统计正确概率；不得改写成“准确率”。
6. 工具返回 `degraded`、`insufficient_input`、`not_trained`、`unavailable` 或 `needs_review` 时，必须保留边界，不得补写看似完整的确定结论。
7. 不输出、复制或提交密钥、令牌、本机绝对路径、用户私有文件、论文附件、模型权重、训练集或 SQLite 运行数据。
8. 不把静态本地文献快照说成实时数据库；在线检索仅在明确调用相应工具时发生。
9. 修改算法时保留缓存版本、坐标口径、checkpoint 条件、降级路径和回归测试；不得按文件名或样本 hash 写特判规则。
10. 上游 MatCurvs checkpoint 缺失时，不得宣称复现官方精度；`official_hybrid_enabled=false` 的结果必须标为替代路径。
11. `local` 与 `public` API 必须共用 `agent.api:app`、业务路由、请求模型和错误协议；入口差异只能放在 `scripts/run_api.py`、`agent/runtime_contract.py` 与鉴权边界。修改接口后必须运行 API 一致性检查，不得为某一入口单独复制或修补业务逻辑。

## 推荐执行顺序

```text
识别任务类型
-> 选择确定性快路径或 MCP 工具
-> 校验输入单位、坐标、文件与参数
-> 执行工具并保存 trace/artifact
-> 根据 provenance 和 limit 组织答案
-> 证据不足时说明需要补充什么，而不是猜测
```

一次分析建议保留：

- 输入文件标识与工具名；
- 图型、曲线数、坐标空间和单位；
- 候选峰、公式、假设、拒绝条件和版本；
- 置信度/质量分的含义；
- `review_required`、`warnings` 和降级原因；
- JSON、CSV、XLSX、PNG 或 ZIP artifact。

## 开发与提交

提交前至少执行：

```bash
python -m compileall -q agent mcp_servers matcurvs_patch materials_data_service scripts
python -m pytest -q agent/tests
python scripts/release_security_check.py
python scripts/scan_secrets.py \
  README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md \
  agent mcp_servers matcurvs_patch materials_data_service scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
```

不得用 `git add -f` 强制添加被忽略的配置、模型、数据、日志、缓存或密钥。

## Codex / MCP 说明

- Mat-AI 的工具通过 `deploy/mcp_registry.json` 暴露为 7 个 MCP Server、44 个工具。
- 本机 Codex 项目配置可生成到 `.codex/config.toml`，该目录被 Git 忽略。
- Codex 在此仓库中直接调用 MCP 工具即可；若需调用完整 Agent，应使用 REST `/v1/chat` 或 `/v1/tools/run`。
- `.jsonl` 文件名、训练清单或日志不是 Codex/MCP 配置文件，也不需要为调用 Agent 创建 `.jsonl`。

## Skill 与配套文档

- `SKILLS.md` 是项目级 Skill 目录与任务→工具映射；它不替代运行时 Tool，也不会自动变成计算结果。
- 运行时的 Skill 策略位于 `agent/request_router.py`、`agent/core.py`、`agent/analyzers/` 和 `matcurvs_patch/characterization_priors.py`。
- 完整架构、降级/重试/通讯规则见 `docs/ARCHITECTURE.md` 与 `docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md`。
