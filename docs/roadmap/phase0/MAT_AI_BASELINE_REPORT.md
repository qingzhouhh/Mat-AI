# Mat-AI ROADMAP 1.0 Phase 0 基线报告

生成时间：`2026-12-30T01:21:25Z`  
仓库：`main` @ `f2dc0b77`  
工作区：已脏，共 `325` 条状态记录；未执行任何 Git 写操作。

## 结论

当前项目作为总体架构骨架基本成立，但尚未满足 MAT-AI ROADMAP 1.0 的完整验收。统一状态为：

- `architecture_alignment=substantially_aligned`
- `local_demo_ready_with_restrictions=true`
- `scientifically_verified=false`
- `release_ready=false`
- `wp11_release_candidate_allowed=false`
- `roadmap_complete=false`

## 当前基础

| 项目 | 事实 | 边界 |
| --- | --- | --- |
| Agent 平台 | Core、planning/routing/execution/verification、Job、Trace、Artifact、Review、Workbench 已实现 | 编排面需收敛，未完成 live 验收 |
| MCP | 7 Server / 44 Tool | STDIO 已审计；HTTP/Tunnel 需 live 服务 |
| API 与测试 | 库存 46 个路由装饰器、145 个测试文件、1306 个测试函数定义 | 代码和测试资产存在不等于当前全量通过 |
| 环境/GPU | WP6.6.2 四 profile 干净重建通过；WP6.6.3 有限 GPU 完整性通过 | 历史隔离证据，不代表本轮 live 复验 |
| 模型 | Manifest 登记 13 项；仓库相对路径可解析 11 项；RAG 外部绑定核验 2 项 | 注册、运行、科学有效、生产批准是不同层级 |

## 科研与模型状态

WP8 D01–D04 已达到受限本地 Demo：`demo_ready=True`、`live_service_verified=False`、`scientifically_verified=False`。MatCurvs 仍是核心 Partial 能力。

WP9.2 已建设 Synthetic Ground Truth（45 样本 / 154 曲线）和 External Reference（48 条数值参考）；Real-world 尚未 materialize（0 样本）。G7 仍未通过。

WP10.7 隔离修复 Dense 索引完整性通过，但无人工 Relevance Gold，候选未入选，`offline_candidate_accepted=False`、`production_promotion_allowed=False`。

WP10.9–WP10.12 表明 BandGap 必须保留历史基线，`training_authorized=false`、`g9_candidate_acceptance_passed=False`、`wp11_release_candidate_allowed=False`。

## 数据与发布边界

MP、JARVIS、Starrydata2 当前仅允许受控本地审计，生产使用和对外暴露均为 fail-closed。JARVIS 子资源与 Starrydata2 图片/标注不能继承主数据集许可结论。

WP6.6.5 记录总量 18 项、当前正式发布阻断 13 项、未解除 15 项。未创建正式 Release Manifest，未执行真实生产回滚。

## 历史口径差异

1. WP6.6.3/WP8.0 曾把两个 RAG 模型记为缺失；WP10.7 后续通过配置的外部模型根目录完成权重绑定和推理。基线同时保留“manifest 相对路径不能解析”和“外部绑定已验证”，不据此批准生产晋级。
2. BandGap 历史 RF 指标可复现，但旧测试集与训练集共享 1,025 个化学体系，不能作为独立泛化证据。

## 结论

当前适合继续本地受限 Demo、注册治理和隔离验证；不能声明 ROADMAP 全量完成、科学有效、生产就绪或 WP11 可进入。
