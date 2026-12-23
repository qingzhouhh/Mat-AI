# 来源与资产边界

本文件说明 Mat-AI 中代码、依赖、模型、数据和输出结果的来源，以及哪些内容不随源码仓库提供。模型准备步骤见 [模型资产说明](MODEL_ASSETS_CN.md)。

## 代码来源

- Mat-AI 的 Agent、API、MCP Server、网页界面、部署脚本和测试位于本仓库。
- 上游 MatCurvs 是独立项目，需按 [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 单独获取需要的版本。
- 项目对上游的适配、规则、降级路径和补丁位于 `matcurvs_patch/`，说明见 [MatCurvs 模块说明](../matcurvs_patch/README.md) 与 [生产适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 外部依赖

运行时会使用 PaddleOCR、RapidOCR、Plottracer、PyMuPDF、Docling/MinerU、pymatgen、ASE、PyTorch、Transformers、FastAPI、MCP SDK 等独立组件。它们各自保留上游许可证，汇总说明见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。

## 模型与本地数据

- 公开上游模型按 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json) 记录的上游仓库和 revision 获取。
- 项目模型文件统一列在 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，本地安装位置见 [模型资产说明](MODEL_ASSETS_CN.md)。
- 模型权重、checkpoint、训练数据、用户论文、本地文献索引、运行数据库和日志不提交到 Git。
- `examples/sample_data/` 只包含 4 个轻量样例和对应 `SHA256SUMS`，用于验证软件链路，不代表实验测量数据。
- 缺少、损坏或不匹配的模型资产必须显示为 `degraded`、`partial`、`unavailable` 或 `missing`，不能生成伪造结果。

## 结果来源

一次分析结果应保留：

- 使用的工具、输入文件和关键参数；
- 坐标空间、标定状态、单位和适用范围；
- 公式、假设、阈值和拒绝条件；
- confidence/质量分及其“非统计概率”说明；
- 降级原因、复核要求和 artifact 路径或哈希；
- 文献页码、数据库来源、模型来源或本地快照边界。

项目源码采用 Apache-2.0 许可证。第三方代码、模型、数据集和论文内容保留各自许可证与引用要求。
