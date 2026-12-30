# WP10.6 Axis Calibration 阶段报告

生成时间：`2026-12-30T08:04:34+00:00`。本阶段只在本地做只读回放、受控映射实验、审计报告和测试；不启动服务、不修改生产轴校准、不训练模型、不读取历史 Holdout，也不执行 Git 写操作。

## 结论

- 受控候选：`guarded_axis_mapping_v1`；状态：`controlled_math_candidate_pending_real_axis_truth`。
- 冻结 WP9 Validation / Test 的 GT 刻度回放均通过：Validation 24/24，Test 18/18。
- 确定性故障用例：17/17 通过；不合格映射均保持 `mapping_ready=false`。
- 这些结果只证明轴映射数学逻辑在给定刻度上的行为，不是 OCR、刻度检测、真实论文 Y 轴校准或科学有效性准确率。

## 治理 Validation 归档基线审计

| 轴 | 轴数 | 基线已校准 | 有可信数值真值 | 已校准且有真值 | 门限内 | 超门限 | 最大归一化误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| X | 22 | 22 | 21 | 21 | 18 | 3 | 0.1723 |
| Y | 22 | 3 | 1 | 0 | 0 | 0 | null |

归档基线原始指标：Axis Detection F1=`1.0000`，Plot Box IoU=`0.9995`，Tick F1=`0.8642`，Strict Tick F1=`0.4000`；X/Y 数值刻度真值覆盖率分别为 `0.9545` / `0.0455`。

归档 X 映射误差：均值 `0.0119`、中位数 `0.0024`、P90 `0.0080`、RMSE `0.0356`。Y 轴没有已校准且有可信数值真值的轴，不能报告 Y 映射准确率。

归档 rows 不含原始 OCR tick 列表和拟合系数，因此本阶段不能从归档结果重新运行 `guarded_axis_mapping_v1`；这里只审计已有坏例风险和真值覆盖缺口。

## 冻结 WP9 合成基准回放

| Split | 样本 | Panel | 轴 | 映射可用 | Scale 正确率 | 最大重建误差 | 门禁 |
|---|---:|---:|---:|---:|---:|---:|---|
| Validation | 12 | 12 | 24 | 24/24 | 1.0000 | 0.000000000 | True |
| Test | 6 | 9 | 18 | 18/18 | 1.0000 | 0.000000000 | True |

回放输入是冻结基准提供的真实 GT tick 值和像素，不是模型从图片中检测出的 tick。冻结 Validation/Test 的 GT 全部为线性轴、均匀刻度，因此本次回放没有验证真实 log 轴或非均匀刻度泛化。Test 只作方向复核，不参与候选选择。

## Axis Type 与异常校准控制

受控候选按以下顺序 fail-closed：解析刻度 → 拒绝冲突重复像素 → 识别占位刻度 → 过滤越界刻度 → 检查两点覆盖与线性/对数歧义 → 在候选 scale 内寻找一致 inlier → 检查残差、覆盖率和 inlier 比例 → 检查 scale 分歧 → 输出 `verified / needs_review / abstained / unsupported`。只有 `verified` 才设置 `mapping_ready=true`。

17 个控制用例覆盖线性、log10、近常数正值、小数跨度量级、非均匀刻度、非单调异常值、越界刻度、非线性残差、两点歧义、低覆盖、占位刻度、声明 scale 冲突、log 非正值和重复像素冲突；通过 17/17。其中 11 个受控拒绝场景中，`permissive_all_tick_fit_v1` 仍会发出映射，而受控候选保持不可用。

## 证据边界与缺口

- 未执行 live OCR，未离线重新检测刻度或坐标轴；只审计既有归档基线并回放 GT 刻度。
- 治理 Validation 的真值覆盖严重偏向 X 轴，Y 轴不能支持校准准确率结论。
- 冻结 WP9 Validation/Test 没有 log 轴和非均匀刻度；相关验证仅来自明确标注的确定性控制用例。
- 真实论文图表的图像权利、独立人工真值和上游 OCR 误差未在本阶段解决。
- 未修改 WP10.1–WP10.5、Stage 4 Holdout、Round 2 Holdout、生产算法或服务。

## 下一步

先按 `AXIS_CALIBRATION_DATA_GAPS.md` 补齐真实论文 Y 轴数值刻度、log/非均匀刻度和 OCR 原始 tick 证据，再考虑把 guarded mapping 接入生产。WP10.7 尚未启动。

状态保持：`model_promotion_allowed=false`、`scientific_validation_complete=false`、`release_ready=false`、`wp10_7_started=false`。
