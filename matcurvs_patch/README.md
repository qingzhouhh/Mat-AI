# MatCurvs 生产适配层

本目录是 Mat-AI 对接 MatCurvs / Plottracer 的生产适配、确定性规则、降级路由和评测保护层。上游 `matcurvs_repo/` 需要单独取得，不复制进本仓库。

## 调用关系

```text
Agent Core / CLI / REST / Codex
  -> mcp_servers/matcurvs_tool.py（6 个曲线工具）
  -> matcurvs_patch（适配、规则、门禁与降级）
  -> 可选 matcurvs_repo / Plottracer / OCR / 本地视觉模型
  -> ToolEnvelope + JSON / CSV / XLSX / overlay artifact
```

缺少上游源码、官方 checkpoint 或 GPU 服务时，工具会保留实际 `source`、`fallback`、`degradation_reasons` 和 `caveat`，不会把替代结果标成官方 checkpoint 输出。

## 主要模块

| 模块 | 职责 |
| --- | --- |
| `official_pipeline.py`、`plottracer_adapter.py` | 上游阶段/schema 适配、Plottracer 调用与降级 |
| `lite_engine.py`、`precision_engine.py` | 无官方权重时的确定性备援与高精度候选路径 |
| `curve_tracer.py`、`curve_count_cv.py` | 多曲线追踪、分离、实例连接和曲线数判断 |
| `foreground_engine.py`、`ink_router.py`、`evidence_ranker.py` | 前景分割、候选路由、证据融合与遮挡/交叉救援 |
| `characterization_priors.py`、`postprocess.py` | XRD、XPS、Raman、EIS 等领域先验和后处理 |
| `inference_runtime.py`、`vision_compat.py`、`runtime_paths.py` | 模型加载、兼容封装和路径解析 |
| `upstream/` | 两个上游训练脚本补丁，保留原始 diff 以便复现 |

## 使用与验证

部署、模型文件和环境准备见：

- [操作与 Harness 接入指南](../docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
- [模型资产说明](../docs/MODEL_ASSETS_CN.md)
- [完整适配、训练、指标与遗留问题](docs/PATCH_AND_OPTIMIZATION_CN.md)

常用核对：

```bash
"$MATERIAL_AGENT_PYTHON" -m pytest -q \
  agent/tests/test_matcurvs_p0_contracts.py \
  agent/tests/test_plottracer_adapter.py \
  agent/tests/test_matcurvs_regressions.py \
  agent/tests/test_p1_pipeline_contracts.py

"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

文档中的阶段指标和本文记录都受采样口径、K 条件和缓存状态约束，不能合并成一个总准确率。
