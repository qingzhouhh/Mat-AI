# WP7 最终发布就绪报告

生成时间：`2026-12-29T06:58:49+00:00`

## 结论

- WP7 判定：`demo_ready_with_restrictions`。
- Candidate：`rc-20261229T065704Z-f2dc0b77d924`。
- Candidate Digest：`c5b86dc58f18a01192347a187b6ba29e5f7257e1a4dfc792c81adef8c5ef8952`。
- 核心平台可以按受限边界演示；四类演示均已跑通；这只表示行为与交付链路可演示，不表示科学准确率或正式生产发布已通过。
- 未关闭阻断：15/18；其中正式发布阻断 13 项，核心 Agent 阻断 1 项。
- 正式 Release Manifest 未创建，`release_ready=false`。

## 四层状态

| 层级 | 状态 | 说明 |
| --- | --- | --- |
| 核心平台 | `demo_ready` | 可演示（行为验收通过，保留降级边界） |
| 四类演示 | `ready_with_restrictions` | 四类演示通过，保留数据/模型/图例/单位边界 |
| 内部研究使用 | `restricted` | 仅限本地研究复核；材料数据仍为 local_audit，模型与数据授权未全部批准 |
| 正式生产发布 | `blocked` | 正式发布 blocked；未创建正式 Release Manifest |

## 候选与门禁

- 非正式候选：`official=false`、`release_manifest=false`、`release_ready=false`。
- 候选资产数：73；工作区干净：否。
- 7 个 MCP Server / 44 个工具；工具注册表、暴露列表与契约数量一致。
- Stage 8 三项门禁重新验收：0/3 可关闭。

| Stage 8 门禁 | 状态 | 可关闭 |
| --- | --- | --- |
| `current_release_audit` | `needs_review` | 否 |
| `evidence_fusion_live_holdout` | `requires_live_dataset` | 否 |
| `rollback_validation` | `needs_review` | 否 |

## 核心能力

- 能力矩阵 12 项：`implemented_real` 11 项，`partially_implemented` 1 项。
- 实时探针 11/11 通过。
- Stage 18 真实链路：7/7 行为验证，28 次工具调用。

| 能力 | 状态 | 边界摘要 |
| --- | --- | --- |
| Agent Orchestrator | `implemented_real` | 实时探针用确定性规划替身验证规划、校验、执行和 Trace 组件。 |
| MCP | `implemented_real` | 工具发现与注册核对使用真实 MCP Server 对象；独立 stdio 协议由 WP7.6 回归命令验证。 |
| PDF | `implemented_real` | 真实 PDF 提取成功；复杂复合 Figure 的 Panel 分割和配方提取仍可能降级。 |
| MatCurvs | `partially_implemented` | 真实图像可以分类并提取曲线，但示例 XRD 计数置信度低，结果明确标记 degraded。 |
| 曲线分析 | `implemented_real` | 峰位、FWHM、面积和拉曼 ID/IG 依赖采样密度、基线与显式参数。 |
| XRD | `implemented_real` | XRD 计算为已知结构的理想运动学粉末谱，不是 Rietveld 精修。 |
| EIS/GCD | `implemented_real` | 没有频率轴时 EIS 只给 Nyquist 几何估计 Rs 和 Rct，不等同于等效电路拟合。 |
| Materials DB | `implemented_real` | MP、JARVIS 和 Starrydata2 仅在 local_audit 模式可读。 |
| Literature | `implemented_real` | 本探针只验证本地静态文献快照，不声称检索实时在线结果。 |
| ELN/Review | `implemented_real` | ELN 探针使用临时 SQLite 数据库，不修改生产 ELN。 |
| Job | `implemented_real` | 任务恢复在临时 SQLite 数据库中验收，不涉及生产队列。 |
| Trace | `implemented_real` | Trace 证明调用、输入输出摘要、状态和错误可追溯，不证明模型答案科学正确。 |

## 四类演示

- 就绪：4/4。

| 演示 | 状态 | 结果约束 |
| --- | --- | --- |
| 论文到实验曲线 | `ready_with_restrictions` | 论文配方提取为降级结果，需要人工复核。 |
| 材料性质查询与证据比较 | `ready_with_restrictions` | 结果来自本地归档的 local_audit 查询，不代表生产 API 已开放。 |
| 电化学曲线分析 | `ready_with_restrictions` | EIS 只做 Nyquist 几何估计，不是等效电路拟合。 |
| 异常任务与人工复核 | `ready_with_restrictions` | 所有失败恢复与人工修订证据均来自临时或隔离数据库。 |

## 数据与模型状态

- 材料数据：local_audit 可读=是；production fail-closed=是；生产授权=否。
- 独立人工真值 Holdout：否。
- 模型资产：登记 13，权重存在 11，受控推理通过 10，可选缺失 2。
- 科学准确率独立验证数：0；模型 profile 准入 0/5。
- 数据权限说明：local_audit 可用于本地审计与演示，不等于生产访问、训练、再分发或公开服务授权。

## 未关闭阻断

- `WP6_5-BLK-001`：模型资产仍通过仓库级符号链接指向未管理外部目录（`open`）
- `WP6_5-BLK-002`：两个项目 checkpoint 仍依赖回退路径（`open`）
- `WP6_5-BLK-003`：目录型视觉模型的批准摘要尚未写入 Manifest（`external_dependency`）
- `WP6_5-BLK-004`：公开上游模型许可与商业/再分发条件未形成批准记录（`external_dependency`）
- `WP6_5-BLK-005`：项目模型、checkpoint 与训练数据谱系尚未取得再分发授权（`external_dependency`）
- `WP6_5-BLK-006`：可选 RAG 模型缺失，rag profile 不能声明可用（`deferred`）
- `WP6_5-BLK-007`：官方 MatCurvs 权重未提供，官方复现口径已排除（`deferred`）
- `WP6_5-BLK-008`：三个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest（`open`）
- `WP6_5-BLK-009`：PaddleOCR 运行缓存权重缺少独立许可与署名证据（`external_dependency`）
- `WP6_5-BLK-011`：Agent CUDA 环境的 sse-starlette 版本与锁文件不一致（`open`）
- `WP6_5-BLK-014`：没有独立、已授权的人工真值 Holdout（`external_dependency`）
- `WP6_5-BLK-015`：正式 Release Manifest 尚未创建（`open`）
- `WP6_5-BLK-016`：缺少经过验证的真实回滚（`open`）
- `WP6_5-BLK-017`：Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成（`external_dependency`）
- `WP6_5-BLK-018`：第三方许可证与 NOTICE/署名材料尚未形成完整发布包（`open`）

## 最终回归

- 必需命令：6/6 通过。
- 命令集合：`full_tests`、`compileall`、`release_security_check`、`secret_scan`、`git_diff_check`、`mcp_stdio_demo`。
- 安全扫描、Secret 扫描、编译检查、MCP stdio 演示和 `git diff --check` 结果见 `wp7_final_regression.json`。

## WP7 未重新验证的项目

- `actual_rollback_verified=false`：没有真实版本切换、恢复和健康检查证据。
- `clean_rebuild_verified=false`：WP7 未重新从空环境安装；WP6.6.2 的历史重建证据单独绑定。
- `gpu_integrity_reverified=false`：WP7 未重跑 GPU 完整性验收；WP6.6.3 的历史结果单独绑定。
- `scientific_accuracy_independently_verified=false`：行为验收与规则自检不等于领域专家确认。

## 交付物

- 候选清单：`wp7_release_candidate_manifest.json`
- Stage 8 门禁复核：`wp7_stage8_gate_reacceptance.json`
- 核心能力矩阵：`wp7_core_capability_acceptance.json`
- 四类演示：`wp7_demo_acceptance.json`
- 最终回归：`wp7_final_regression.json`
- 最终验收：`wp7_acceptance.json`
- 产物 SHA-256 清单：`wp7_artifact_manifest.json`
- 演示操作说明：`docs/DEMO_GUIDE.md`

本阶段在 WP7 完成后停止；不提交 Git，不创建正式 Release Manifest，不进入正式发布或部署。
