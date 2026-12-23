# Changelog

本文件记录 Mat-AI 面向使用者的重要变化。格式参考 Keep a Changelog，版本号遵循语义化版本。

## [Unreleased]

### Added

- 新增 `examples/sample_data/`，随源码提供显微图、XRD 图、合成峰位曲线与 Raman D/G 曲线 4 个可公开样例及 `SHA256SUMS`。
- 新增 `scripts/download_model_assets.py` 与可选依赖 `deploy/requirements-model-download.txt`，支持固定上游 revision、私有项目模型包、本地离线发布目录、`--dry-run` 和完整性校验。
- 在模型资产清单中固定 5 个公开上游模型的 Hugging Face revision，并登记 Qwen3-14B Q4_K_M 的大小与 SHA-256。
- 新增项目模型仓库 `qingzhouhh/Mat-AI-model`：集中发布 Axis/Legend、foreground、instance router、两个 JSON 线性模型与 band-gap 模型；许可证确认前按受控资产处理。
- 新增 [`SKILLS.md`](SKILLS.md)，说明六类任务的触发条件、推荐工具、硬边界和代码落点。
- 新增 [`docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md`](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)，统一降级、四层 Max Try 和 REST/SSE/MCP/stdio/Unix socket 通讯边界。
- 新增 MatCurvs 官方链路与当前生产链路的纵向彩色对比图，并说明不同评测口径不能直接相加。
- 新增 [`docs/README.md`](docs/README.md)、[`CONTRIBUTING.md`](CONTRIBUTING.md) 和本变更记录。
- 依赖拆分为 API、核心、视觉、完整 Agent 和开发五类清单。
- 将最小公共 XRD 基线（NaCl、Si、α-SiO2）和静态实体先验放入源码资源包；干净 clone 可运行本地 XRD 与实体消歧，`data/` 中的运行时资产仍优先且不进入 Git。

### Changed

- README 改为面向首次使用者的入口页，突出 5 分钟快速开始，并把部署、架构和实验细节交给权威文档。
- 统一全部公开文档为面向部署者和使用者的表述：增加最短部署路线、六类 Skill 与七个 MCP Server 的映射，并把文件相关说明统一为“选择文件 / 提交文件 / 用户文件”。
- GitHub Actions 改为运行完整 `agent/tests` 测试集，并统一执行发布安全检查与 Secret 扫描。
- 安全扫描范围加入 `SKILLS.md`、贡献指南、变更记录和文档索引。
- Docker Agent 镜像显式复制依赖拆分后的全部 requirements 文件。
- 更新早期 Agent 系统设计文档，明确哪些能力已经实现、哪些仍属于路线图。

### Fixed

- 缺少可选外部 MatCurvs 源码时，相关测试显式跳过；私有 Hold90 评估报告和 53 MB 本地文献索引不再造成公开 CI 失败。
- 统一操作指南中的依赖安装命令，避免重复或遗漏 API/核心/视觉依赖。
- 修复 NumPy 2.4 移除 `np.trapz` 后曲线、Raman、GCD 和 XPS 计算失败的兼容问题。
- 补齐全量测试实际使用的 `smact`、`pypdf`、`requests` 和 `qwen-vl-utils` 依赖声明。

## [0.1.0] - 2026-12-22

### Added

- 首次公开 Mat-AI 源码快照：FastAPI/SSE、SQLite Job、四类资源 Worker、Agent Core、7 个 MCP Server 与 41 个工具。
- 图谱、PDF、材料计算、Materials Project、本地文献和 ELN 工作流。
- MatCurvs 生产适配层、模型资产清单、发布安全检查和完整部署文档。
