# Stage 18：Agent 端到端验收

Stage 18 验证材料 Agent 能否通过已注册工具完成真实端到端任务，同时确认降级、人工审核和 Trace 边界没有被隐藏。验收通过表示链路行为符合预期，不代表科学结论已经过领域专家确认，也不代表正式发布已就绪。

当前结论为 `verified_with_explicit_boundaries`：

- 7/7 条任务链路完成真实输入与可检查输出验证。
- 28 次工具调用均写入临时 Trace Store，可重建任务级 Trace Bundle。
- E2E 2 和 E2E 6 的 BandGap 本地模型推理与实际 `predict_property` 调用通过 `trace_id` 关联。
- 异步任务状态机与人工修订流程在临时数据库中通过验收。
- `science_verified=false`、`production_exposure_verified=false`、`release_ready=false`。

## 1. 七条真实链路

| 链路 | 任务 | 实际路径 | 输出边界 |
| --- | --- | --- | --- |
| E2E 1 | 论文分析 | 真实 P06 PDF → 文档解析 → 配方草稿 → Figure/Panel/Caption | 配方草稿为 `degraded`，需人工审核 |
| E2E 2 | 材料查询 | `Si` → 组成解析 → 材料解析 → MP 属性 → BandGap 模型 | 模型预测不是实验值，MP 访问为 `local_audit` |
| E2E 3 | 跨库查询 | `TiO2` → MP/JARVIS → 确定性结构聚类 → 方法边界比较 | 单位和来源保留；计算方法未确认等价，比较保持 `needs_review` |
| E2E 4 | 实验曲线查询 | Starrydata2 `Li|S` → 曲线 CSV → `analyze_curve_file` | 保留真实单位和 DOI，通用摘要不替代专门实验结论 |
| E2E 5 | 论文图表提取 | 真实论文 Panel → 图型识别 → CV 计数 → MatCurvs → CSV/XLSX/JSON/overlay | CV 计数低置信度保持 `degraded`，坐标不冒充全量物理标定 |
| E2E 6 | 材料科学分析 | `SiO2` → 组成、结构、模型、MP、文献、Starrydata2 | 多类证据并列，科学结论仍需复核 |
| E2E 7 | 综合研究任务 | 文献、论文实验条件、实体解析、MP/JARVIS、Starrydata2、MatCurvs | 汇总证据并保留外部数据与图谱标定边界 |

## 2. 可靠性验证

任务恢复在临时 SQLite 数据库执行，覆盖：

- `request_id` 幂等与输入冲突；
- 队列领取、进度、checkpoint 和有序事件；
- queued 任务取消、running 任务协作取消；
- 过期租约重排、`max_attempts` 耗尽；
- 任务 timeout、总 deadline 与重试策略；
- ToolExecutor 超时重试与 `degraded` fallback 夹具。

本验收验证持久化状态机和隔离夹具，不宣称已经实跑完整 Worker 进程调度，因此报告中的 `worker_process_execution_verified=false`。

人工修订在隔离项目根目录执行，覆盖：

- 审核决定与修正内容持久化；
- 父提取 JSON 的 SHA-256 前后不变；
- 修正 JSON、训练记录和 revision manifest 分目录落盘；
- 相同修正重复提交保持幂等；
- 不改动生产审核库或生产产物。

## 3. 运行

需要现有样例 PDF、本地外部数据审计快照、BandGap 模型和可用 MatCurvs 依赖。运行前不下载数据、不训练模型、不访问生产服务。

```bash
PY=/root/autodl-tmp/local-llama/venv/bin/python

"$PY" scripts/run_stage18_acceptance.py --overwrite --json
"$PY" -m pytest -q agent/tests/test_stage18_agent_e2e.py
```

脚本默认拒绝覆盖已有结果；重跑时显式增加 `--overwrite`。运行期间会临时设置 `MATERIALS_DATA_ACCESS_MODE=local_audit` 和隔离的 MatCurvs 输出/缓存目录，结束后恢复原环境变量。

## 4. 输出

| 文件 | 内容 |
| --- | --- |
| `data/reports/stage18/stage18_acceptance.json` | 总结论、检查项、验收级别与阻断项 |
| `data/reports/stage18/stage18_acceptance.md` | 可读验收摘要 |
| `data/reports/stage18/stage18_e2e_matrix.json` | 七条链路、工具调用、检查项与产物完整性 |
| `data/reports/stage18/stage18_trace_audit.json` | Trace 持久化、哈希、模型关联与 Bundle 重建结果 |
| `data/reports/stage18/stage18_job_recovery_audit.json` | 任务状态机与重试/降级夹具结果 |
| `data/reports/stage18/stage18_review_revision_audit.json` | 人工修订不可变性与幂等结果 |

报告会清理本机和临时绝对路径。Trace 原文只写入临时数据库，不复制到工作区报告。

## 5. 尚未关闭的边界

- 科学结论和模型准确率仍需独立领域验证，不能用行为验收代替。
- MP、JARVIS、Starrydata2 仅以 `local_audit` 模式参与验收，未授权生产暴露。
- PDF 配方草稿、部分 MatCurvs 曲线计数和像素坐标结果仍需人工复核。
- Stage 8 的发布门禁尚未关闭，正式 Release Manifest 与回滚验证不在本阶段生成。
- 当前 `release_ready=false`。Stage 18 通过不会改变 Stage 8 状态，也不会创建正式发布清单。
