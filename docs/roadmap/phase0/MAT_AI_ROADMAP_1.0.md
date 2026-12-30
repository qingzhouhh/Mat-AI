# Mat-AI ROADMAP 1.0 执行版

生成时间：`2026-12-30T01:21:25Z`  
本文件是 ROADMAP 1.0 的执行索引，不改变原始路线图定位、原则与硬门禁。

## 当前状态

- Phase 0：本基线包完成后可标记 `phase0_baseline_complete=true`；
- 平台：受限本地 Demo 可用；
- 科学验证：G7 未通过；
- 模型晋级：G9 未通过，WP11 不允许；
- 发布：`release_ready=false`。

## 执行顺序

### Phase 0：统一基线（本轮）

生成基线报告、架构、能力矩阵、模型审计、数据矩阵、技术债、执行版路线图和验收 JSON。所有结论绑定真实文件及 SHA-256。

### Phase 1：编排与治理基础

1. 收敛单一 Agent Orchestrator；
2. 统一工具质量契约和跨工具 Trace；
3. 建立 Material/Structure/Evidence/Permission Registry 契约；
4. 将模型注册表升级为独立准入表；
5. 仅做隔离测试，不改生产数据、配置和服务。

### Phase 2：科研工作流产品化

D01–D04 统一输入输出 Schema，接入 Registry、Verifier、Trace、Artifact、Review；补真实实验数据与合法论文图像。无独立真值时 MatCurvs 保持 Partial。

### Phase 3：数据与知识治理

组件级许可与权限注册、外部来源审批、Paper Group 去重切分冻结、版本与变更审计。未知权限继续保持 fail-closed。

### Phase 4：模型独立准入

按 RAG、MatCurvs、BandGap、MLIP 分别关闭数据、运行、依赖、科学和许可门禁。任何训练、下载、安装和生产晋级均需单独授权。

### Phase 5：平台与发布

经单独授权做 live API/Worker/MCP/Workbench 验收、真实隔离部署与回滚、环境重审；仅在 G7/G9 和强制发布门禁关闭后创建 Release Manifest 并考虑 G10/G11。

## 硬门禁

- G7 未通过，不得声明科学验证完成。
- G9 未通过，不得进入 WP11。
- 无独立参考数据，不得用模型推断补齐真值。
- 无组件级授权，不得生产使用或对外暴露外部数据。
- 无真实 live 证据，不得声明服务已验证。
- 无真实回滚证据，不得声明可生产回滚。
