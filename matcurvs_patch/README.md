# MatCurvs 适配模块

这里放的是 Mat-AI 对接 MatCurvs 和 Plottracer 的代码，包括数据转换、确定性规则、失败回退和回归测试。上游 `matcurvs_repo/` 需要单独获取，不复制到本仓库。

## 调用关系

```text
Agent Core / CLI / REST / Codex
  -> mcp_servers/matcurvs_tool.py（6 个曲线工具）
  -> matcurvs_patch（适配、规则、检查与降级）
  -> 可选 matcurvs_repo / Plottracer / OCR / 本地视觉模型
  -> ToolEnvelope + JSON / CSV / XLSX / overlay artifact
```

缺少上游源码、官方 checkpoint 或 GPU 服务时，结果里会写明实际的 `source`、`fallback`、`degradation_reasons` 和 `caveat`，不会把备用流程冒充成官方 checkpoint 输出。

## 主要模块

| 文件或目录 | 做什么 |
| --- | --- |
| `official_pipeline.py`、`plottracer_adapter.py` | 转换上游数据格式，调用 Plottracer，失败时切换备用路径 |
| `lite_engine.py`、`precision_engine.py` | 没有官方权重时使用的本地算法和高精度候选路径 |
| `curve_tracer.py`、`curve_count_cv.py` | 多曲线追踪、分离、实例连接和曲线数判断 |
| `foreground_engine.py`、`ink_router.py`、`evidence_ranker.py` | 找曲线墨迹、选择候选路径、处理遮挡和交叉 |
| `characterization_priors.py`、`postprocess.py` | XRD、XPS、Raman、EIS 等领域先验和后处理 |
| `inference_runtime.py`、`vision_compat.py`、`runtime_paths.py` | 加载模型、兼容不同运行环境和查找文件路径 |
| `data_governance/` | 统一样本与标注 Manifest、图像质量与去重、分组切分、Holdout 锁定、许可查询和可复现合成数据 |
| `pseudolabels/` | 候选统一、A/B/C 仲裁、Validation 阈值校准、人工审核、不可变版本、完整性校验和回滚 |
| `model_optimization/` | Foreground、Embedding、Tracking、Curve Count、Axis 与 Evidence Fusion 的治理数据读取、评估、晋级门禁和实验登记 |
| `upstream/` | 两个上游训练脚本补丁，保留原始 diff 以便复现 |

## 怎么验证

部署、模型文件和环境准备见：

- [部署与 Codex 接入指南](../docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
- [模型与运行组件](../docs/MODEL_ASSETS_CN.md)
- [阶段四模型优化结果](../docs/MODEL_OPTIMIZATION_STAGE4_CN.md)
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

文中的单项指标会受测试样本、曲线数 K 的设置和缓存状态影响，不能直接合成一个总准确率。
