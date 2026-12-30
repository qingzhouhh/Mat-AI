# WP8 模型集成报告

- RAG：Qwen3-Embedding-0.6B 与 BGE Reranker v2-m3 文件存在、Manifest 绑定成功、真实 hybrid 检索执行成功。
- 索引：Dense 14872 条，BM25 14877 条，存在 5 条差异。
- MLIP：MACE-MP-0b3 Medium 权重存在且 SHA-256 已重新记录，但依赖、登记和许可证据未闭合，状态 blocked。
- BandGap 与其他既有模型不属于本轮新增范围；没有下载、替换或重新训练任何权重。

## 边界

模型文件存在、接口可用、运行可用、科学验证通过是四个不同状态；本报告只确认前两者和 RAG 的真实运行。
