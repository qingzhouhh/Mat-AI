# 阶段 0 验收报告：项目盘点与基线冻结

审计快照：`f2dc0b7`  
报告日期：2026-12-24  
范围：仅盘点、记录和冻结基线；未修改业务代码、配置、模型、数据或 Git 历史。

## 1. 验收结论

**阶段 0 技术验收：通过。**

项目现在具备一份可追溯到代码和资产清单的现状记录，生产路径、实验候选、模板能力和未完成能力已经分开。现有指标已被赋予明确的数据集、模式、坐标空间和模型条件；无法公开复现的结果也已登记，不再被当作默认可复现精度。

本结论不表示系统没有遗留问题，也不表示可以跳过后续阶段。主要风险见 [已知问题清单](known_issues.md)。

## 2. 计划项验收

| 计划验收项 | 状态 | 验收证据 |
| --- | --- | --- |
| 完成项目结构盘点 | 通过 | [项目结构](project_structure.md)、[模块依赖](module_dependency.md) |
| 完成大文件函数清单 | 通过 | [大文件与函数](large_files.md)、[Agent 函数职责](agent_function_inventory.md)、[MatCurvs 函数清单](matcurvs_function_inventory.md) |
| 完成模型资产清单 | 通过 | [模型、Checkpoint 与基线](model_inventory.md) |
| 完成数据集清单 | 通过 | [数据集与标注资产](data_inventory.md) |
| 完成生产能力与实验能力区分 | 通过 | 本报告第 3 节、[模型与基线](model_inventory.md) |
| 固定基线评估协议 | 通过 | [统一评估协议](../evaluation/evaluation_protocol.md)、`configs/evaluation/`、`scripts/validate_evaluation_report.py` |
| 记录基线权重 SHA256 | 通过 | [模型资产摘要](model_inventory.md) 第 2 节 |
| 记录无法复现的历史结果 | 通过 | [历史结果边界](model_inventory.md) 第 7 节 |
| 确定第一轮重构兼容接口 | 通过 | 本报告第 5 节 |

## 3. 当前能力分层

### 3.1 生产能力

- Studio、Chat、REST、CLI 和 MCP 入口；`local` 与 `public` 共用 `agent.api:app` 和业务路由。
- Job Store、4 类 Worker、工具注册、Trace、Review 和 Artifact 下载。
- 7 个 MCP Server、41 个工具的确定性调度。
- 文献检索、PDF/Figure 处理、材料组成与物相解析、Materials Project 查询、结构计算和 ELN。
- MatCurvs CV/Lite 基线、Plottracer 辅助路径、Axis/Legend 模型和 OCR 回退。
- 超时、重试、降级、科研可用性边界和 GPU 完整性探针。

### 3.2 实验或受控候选

- Foreground hybrid checkpoint：仅在受保护分支使用。
- Instance / Centerline checkpoint：由 ink-support router 受控选择，`production_promoted=false`。
- Evidence Fusion Ranker v3：当前 `use_evidence_ranker=false`，只有分组 CV 证据。
- Curve Connection Scorer v1：用于连接候选排序，失败时回退确定性代价。
- 官方 MatCurvs hybrid 适配：当前 `official_hybrid_enabled=false`。

### 3.3 模板能力

- `_render_spectrum_templates` 等函数生成的是示意谱图，用于展示和交互，不是实验测量、精修输出或真实材料图谱。
- 输出必须保留“示意/模板”属性，不能与上传样品或数据库计算图谱混写。

### 3.4 尚未完成

- 统一 Model Registry、Inference Adapter 和机器可查的有效运行配置。
- 训练平台与在线 Agent 队列的彻底隔离。
- 覆盖私有数据与公开数据的独立公开 Mini-Holdout。
- 全部模型的统一命令行评估入口和端到端增益证明。
- 统一的数据许可、审核、来源、分组和哈希 manifest。

## 4. 已冻结基线

### 4.1 数据边界

锁定的内部 Hold90 含 90 个面板、203 条 GT 曲线。`l1_instance_v3_overlap_ignore` 的验证集与实例 hold 全部来自同一来源；其中实例 hold 的 89 个面板全部与 Hold90 重合，不能充当第二份独立 Holdout。Hold90 原始数据不进入公开仓库。

因此，下列 Hold90 数字是内部版本 Gate，不是外部安装后默认可复现的产品精度。

### 4.2 模型和链路基线

| 项目 | 条件 | 冻结结果 | 生产状态 |
| --- | --- | --- | --- |
| Foreground | 二值 mask 指标 | IoU `0.5016507336`、F1 `0.6681323724` | 受保护候选 |
| Instance / Embedding | Locked hold，LR@0.5 | `0.3419476` | `production_promoted=false` |
| Ink-support router | Locked hold，Panel LR@0.5 | `0.4817 -> 0.4928` | `runtime_enabled` |
| Evidence ranker v3 | 论文分组 CV | matched IoU `0.5014 -> 0.5208` | 当前关闭 |
| Connection scorer v1 | Grouped CV | Accuracy `89.41%`、ROC-AUC `0.9179` | 规则可开关 |
| Band-gap RF | 测试集回归 | R² `0.6151`、MAE `0.7307 eV` | 近似预测 |
| MatCurvs Hold90 v92 | Oracle-K、Native、冷缓存 | Panel LR@0.5/0.6/0.7：`70.00% / 50.35% / 25.85%` | 锁定回归基线 |
| MatCurvs Hold90 v93 | Auto-K | Exact-K `61.11%`、MAE `0.60` | 锁定 Auto-K 基线 |

`p0p1p2` 的 Native Panel LR@0.5/0.6/0.7 为 `69.72% / 49.57% / 24.52%`，低于 v92，`promoted=false`，不计入锁定基线。

## 5. 第一轮重构兼容接口

阶段 1 拆分 MatCurvs 时必须先保持以下契约，再移动实现：

1. 保留 6 个 MCP 公共函数签名及其参数默认值：
   `extract_curves`、`extract_curves_precision`、`count_chart_curves`、`count_chart_curves_consensus`、`count_chart_curves_cv`、`classify_chart_panel`。
2. 保留结果中的 `status`、`source`、`warning/caveat`、`confidence`、`coordinate_space`、`review_required`、降级原因和 artifact 字段。
3. 在迁移期间保留旧函数名作为兼容导出，直到内部和外部调用方全部切换。
4. GPU 锁、缓存键、模型加载顺序、阈值、候选排序和降级链先保持行为不变。
5. 将 `agent.service_queue` 的并发控制抽象为可注入接口；不改变当前槽位语义。
6. 拆分前后使用同一输入比较结构化结果、artifact 列表、错误状态和耗时；不只比较最终文字回答。

## 6. 验证边界

阶段 0 交付物是审计、协议和校验工具，不包含模型升级。以下内容未在本阶段执行：

- 未重训任何模型，未更新任何权重。
- 未更改 `config.json`、推理开关或服务启动方式。
- 未运行模型优化实验，因此不报告新的算法增益。
- 未提交 Git；所有改动保留在工作区等待验收。

## 7. 本次本地校验

以下检查均在未修改业务代码和配置的前提下执行：

| 检查 | 结果 |
| --- | --- |
| `git diff --check` 与评估 JSON 解析 | 通过 |
| 文档相对链接检查 | 59 个链接，无缺失 |
| 评估契约测试 `agent/tests/test_evaluation_contract.py` | 5 项通过 |
| 发布安全与密钥扫描 | 0 项失败、0 项发现 |
| `full_demo` 模型资产检查与 SHA256 校验 | 11/11 通过 |

模型资产检查中的两个 Qwen-VL 目录仍只验证目录存在性，未形成逐文件哈希；这项限制已记录在 [模型资产审计](model_inventory.md)。

