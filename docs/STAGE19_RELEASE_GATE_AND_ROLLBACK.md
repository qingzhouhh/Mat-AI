# Stage 19：发布门禁、回滚与模型扩展审计

Stage 19 检查项目是否具备正式发布条件，并核对模型扩展接口与回滚准备情况。本阶段执行的是只读发布审计：不创建正式 Release Manifest，不停止服务，不切换项目分支，也不执行真实回滚。

当前本地审计结论为 `audit_complete_release_blocked`：

- 12 项发布门禁均已有结果，当前正式发布绑定通过数为 `0`，发布阻断项为 `12`。
- Stage 8 仍为 `needs_review`，待关闭项为 `current_release_audit`、`evidence_fusion_live_holdout` 和 `rollback_validation`。
- 项目中没有正式 Release Manifest，因此 `release_ready=false`。
- 临时 Git 夹具能够生成 `v2 → v1` 回滚计划；真实回滚没有执行，`actual_rollback_verified=false`。
- BandGap、晶体结构、MLIP 和主动学习接口已完成边界审计；`science_verified=false`。

## 1. 发布门禁

| # | 门禁 | 当前结果 | 说明 |
| ---: | --- | --- | --- |
| 1 | 代码检查 | `needs_review` | 当前工作树未提交，报告未绑定正式候选提交 |
| 2 | 单元测试 | `needs_review` | 有本地测试文件，缺少正式候选的聚合结果 |
| 3 | MCP 契约测试 | `needs_review` | Stage 7 报告不是当前提交的绑定验收 |
| 4 | Agent E2E 测试 | `local_verified_unbound` | Stage 18 的 7 条链路通过，但未绑定正式发布 |
| 5 | 模型加载测试 | `partial_local_evidence` | 本地模型记录可用，正式模型清单仍不完整 |
| 6 | 模型真实推理 | `local_verified_unbound` | BandGap 本地推理与 SHA-256 可核验 |
| 7 | 数据来源与权限 | `blocked_for_release` | MP、JARVIS、Starrydata2 仅允许 `local_audit` |
| 8 | Trace | `local_verified_unbound` | Trace 持久化与回放已有本地证据 |
| 9 | 故障注入 | `local_verified_unbound` | 已有本地故障处理证据，未绑定正式发布 |
| 10 | 安全扫描 | `scanned_current_worktree_unbound` | 扫描已执行，但结果绑定的是未提交工作树 |
| 11 | Release Manifest | `blocked` | 正式发布清单不存在 |
| 12 | 回滚验证 | `blocked` | 只有隔离夹具中的计划验证，没有真实回滚 |

门禁通过要求是：状态为 `verified_release_bound` 且 `release_bound=true`。本地行为通过、测试夹具通过或规则自检都不能替代正式发布绑定。

## 2. 模型扩展接口

| 接口 | 当前实现 | 审计结论 |
| --- | --- | --- |
| BandGap 性质预测 | 本地随机森林权重真实推理，记录模型 SHA-256 | `verified`；样本级不确定度为 `unavailable`，预测值不能当作实验值 |
| 晶体结构服务 | `pymatgen` 读取 CIF/POSCAR，检查晶格、位点、密度和邻居图 | 确定性解析，不是生成模型 |
| MLIP | 提供能量、力、应力接口与物理校验清单 | 当前没有真实权重，返回 `requires_live_model`，不输出伪预测 |
| 不确定性/主动学习 | 对候选样本按未校准启发式规则排序，等待人工审核 | 空队列返回 `requires_live_dataset`；测试夹具标记 `fixture_only=true`，不会进入训练集 |

本阶段不训练 MLIP，不让 Agent 调度训练，也不把未校准排序分数写成置信概率。

## 3. 回滚审计

回滚审计只在临时 Git 仓库中创建两个版本化发布清单，验证以下内容：

- 当前版本和上一版本元数据可读取；
- Git Commit 祖先关系可校验；
- 模型、配置和依赖文件摘要可校验；
- `plan_rollback_release` 能输出带校验步骤的操作命令。

该夹具不操作项目仓库、不写入正式发布目录，也不启动或停止服务。真实回滚仍需要正式发布版本、目标环境、操作窗口和回滚后的健康检查，因此当前结果为 `actual_rollback_verified=false`。

## 4. 运行

```bash
PY="${MATERIAL_AGENT_PYTHON:-.venv/bin/python}"

"$PY" scripts/run_stage19_acceptance.py --overwrite --json
"$PY" -m pytest -q agent/tests/test_stage19_release_and_rollback.py
```

默认不带 `--overwrite` 时会拒绝覆盖已有 Stage 19 报告。需要隔离输出时可指定 `--output-dir /path/to/output`。验收要求本地存在 BandGap 权重、样例结构和发布安全检查脚本。

## 5. 输出

| 文件 | 内容 |
| --- | --- |
| `data/reports/stage19/stage19_acceptance.json` | 总结论、检查项、验收级别、阻断项和操作边界 |
| `data/reports/stage19/stage19_acceptance.md` | 可读摘要 |
| `data/reports/stage19/stage19_release_gate_audit.json` | 12 项门禁状态、发布绑定和证据 |
| `data/reports/stage19/stage19_rollback_readiness.json` | 临时夹具计划结果和真实回滚状态 |
| `data/reports/stage19/stage19_model_extension_audit.json` | 模型资产、服务探针和模型扩展边界 |

报告会清理工作区和临时目录的绝对路径。

## 6. 释放条件

只有满足以下条件后，才应生成正式 Release Manifest 并把 `release_ready` 改为 `true`：

1. 候选代码已经提交，工作树干净，并绑定明确 Commit。
2. Stage 8 的 3 个待关闭项全部关闭。
3. 12 项门禁全部形成与当前候选版本绑定的通过证据。
4. 模型、数据、配置和依赖清单存在，摘要与授权范围完整。
5. 在目标环境执行一次真实回滚演练，并完成健康检查和 Trace 记录。
6. 外部材料数据的生产访问和科学结论边界经过明确批准。

当前运行没有执行 Git 提交或推送，没有创建正式 Release Manifest，没有修改生产模型、服务、配置或数据库，没有下载数据、训练模型或运行 Holdout。
