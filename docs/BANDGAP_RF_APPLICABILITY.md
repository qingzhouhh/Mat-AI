# BandGap Random Forest 适用范围与拒绝策略

本文档定义现有冻结模型 `models/band_gap_rf.pkl` 的调用边界。它不构成新模型训练、模型晋级或科学验证授权。

## 模型身份与输入契约

- 模型：历史 `RandomForestRegressor`，模型 ID 为 `band_gap_rf`。
- 权重 SHA-256：`f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e`。
- 输入：单一化学式，以及由该化学式确定的 11 维成分统计特征。
- 特征顺序：元素数、总原子数，元素原子序数的均值/标准差/最小值/最大值，元素电负性的均值/标准差/最小值/最大值，平均原子量。
- 该模型是成分级模型，不使用晶胞、原子坐标、晶体对称性、缺陷、温度、压力、合成路径或实验条件。

11 维特征的历史实现保存在 `agent/featurize.py`，为保持旧实验可复现，其实现不得在治理路径中重写。`model_services/bandgap_input_guard.py` 在调用前独立执行严格公式解析、元素支持检查、缺失特征检查和特征向量检查。

## 历史指标与证据边界

模型元数据记录旧测试集 R²=0.6151、MAE=0.7307 eV。WP10.8/WP10.9 已确认旧训练集和旧测试集共享 1,025 个化学体系，且 1,185 条旧测试样本属于训练集已出现的化学体系。因此，这些指标只能作为历史基线，不能作为独立泛化证据。

WP10.9 在训练集内部建立了 70/15/15 化学体系分组切分和 5 折分组 CV，各槽之间无化学体系、精确化学式和 legacy `mpid` 重叠。该切分仅是内部实验设计，不是独立 Holdout。当前数据许可仍为 `review_required` / `pending_review`，模型资产许可仍为 `UNVERIFIED`，`training_authorized=false`。

## 元素支持范围

WP10.9 元素支持 Schema 覆盖 118 个元素：

- 85 个元素在旧特征表中具有模型所需的原子序数、电负性和原子量。
- 33 个元素不支持，包含 `Ac/Np/Pa/Pu` 等。
- `He/Ne/Ar` 的 Pauling 电负性在当前契约中是 `not_applicable`，旧 `featurize()` 用 2.0 替换 0.0 的行为只保留用于历史复现，不能用于新的治理调用。
- 原子半径不在当前 11 维模型输入中，因此其缺失不会被伪装成模型特征。

“元素受支持”不等于模型对任意元素组合都具有可靠泛化能力。超过训练分布、尚无可靠标签组合或需要独立科学验证的请求仍必须人工审核。

## 调用于结果语义

新调用统一返回 `applicability_status`、`prediction_status`、`reason_codes`、`warning_codes`、`model_weight_hash`、`feature_schema_version`、`input_fingerprint`、`trace_id` 和 `evidence_refs`。模型执行成功表示只读模型被调用且返回有限数值，不表示科学有效性、独立验证或发布许可已经通过。

当前模型没有经过校准的样本级不确定性估计，因而不输出置信区间。训练集 R²/MAE 不得改写成单条预测的置信度。

## 拒绝策略

| 场景 | 状态 | 模型调用 | 处理 |
| --- | --- | --- | --- |
| 合法公式、支持元素、电负性完整、无未支持条件上下文 | `accepted` | 允许 | 经权重 SHA-256 校验后进入历史 RF |
| 含 `Ac/Np/Pa/Pu` 等不支持元素 | `unsupported_input` | 禁止 | 返回拒绝原因，不删除或改写元素 |
| `He/Ne/Ar` 等必需电负性缺失 | `missing_feature` | 禁止 | fail-closed，不沿用 2.0 默认值 |
| 公式无法严格解析 | `invalid_formula` | 禁止 | 不猜测化学式 |
| 特征维度错误、与化学式不一致或显式条件超出模型范围 | `out_of_scope` | 禁止 | 返回范围边界，不修改输入使其通过 |
| 调用方给出的组成/元素与化学式不一致 | `needs_review` | 禁止 | 保留输入摘要供人工核对 |
| 模型文件缺失、元数据缺失或 SHA-256 不一致 | `model_unavailable` | 禁止 | 不回退到其他模型 |
| 推理异常、输出非有限值或历史模型返回非成功状态 | `prediction_failed` | 已尝试 | 明确失败，不回退、不伪造数值 |
| 证据不足 | `needs_review` | 禁止或隔离 | 人工复核 |

## Agent / MCP 边界

Agent 只能通过 Guard 后的 `predict_property` 入口调用 BandGap 模型。自然语言不能覆盖 Guard；调用方不能自行补齐缺失元素属性，也不能把 `prediction_available` 改写成“科学验证通过”。入参、模型指纹、适用性状态、输出值和 Trace ID 必须一起保留。

该文档不授权训练、模型替换、生产切换、公开发布或把预测当作 DFT/实验真值。
