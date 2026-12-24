# 代码、模型和数据来源

本页说明 Mat-AI 里的代码、依赖、模型和结果分别来自哪里，以及哪些文件不随 Git 仓库提供。模型下载和放置见 [模型与运行组件](MODEL_ASSETS_CN.md)。

## 代码来源

- Mat-AI 的 Agent、API、MCP Server、网页界面、部署脚本和测试位于本仓库。
- 上游 MatCurvs 是独立项目，需要按 [部署指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 单独获取。
- 本项目对 MatCurvs 的适配、规则、回退路径和补丁放在 `matcurvs_patch/`，说明见 [MatCurvs 模块说明](../matcurvs_patch/README.md) 和 [适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 外部依赖

运行时会用到 PaddleOCR、RapidOCR、Plottracer、PyMuPDF、Docling/MinerU、pymatgen、ASE、PyTorch、Transformers、FastAPI、MCP SDK 等组件。它们各自沿用上游许可证，汇总见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。

## 模型和数据

- 公开上游模型的仓库和版本由 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json) 固定。
- 项目模型统一放在 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，本地路径见 [模型与运行组件](MODEL_ASSETS_CN.md)。
- 模型权重、checkpoint、训练数据、用户论文、本地文献索引、运行数据库和日志不提交到 Git。
- `examples/sample_data/` 只有 4 个轻量样例和对应的 `SHA256SUMS`，用于检查软件是否正常，不是实验数据。
- 模型缺失、损坏或版本不匹配时，会显示 `degraded`、`partial`、`unavailable` 或 `missing`，不会补造结果。

## 结果里保留哪些来源信息

一次分析结果通常会记录：

- 用了哪个工具、哪个输入文件和哪些关键参数；
- 坐标空间、是否完成标定、单位和适用范围；
- 公式、假设、阈值，以及什么时候拒绝计算；
- confidence 或质量分，并说明它不是统计概率；
- 失败原因、是否需要人工复核，以及结果文件路径或哈希；
- 文献页码、数据库来源、模型来源，或本地快照的时间范围。

项目源码采用 Apache-2.0 许可证。第三方代码、模型、数据集和论文内容保留各自许可证与引用要求。
