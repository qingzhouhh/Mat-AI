# WP10.6 Axis Calibration v2 Freeze Lineage

本文件说明 WP10.6 Axis Calibration 从 v1 到 v2 的重新冻结关系。它不改变科学结论和发布门禁。

## 版本标识

- `freeze_version`: `v2`
- `revision_id`: `wp10.6-axis-calibration-v2`
- 当前活动配置：`configs/model_optimization/axis_calibration_v2.json`
- 当前配置 SHA-256：`cfa9bb288a50e1959ce92dae9f7a8616c60b579dae8ed0626c61cde1efd8b8a0`

## 被取代的历史冻结

- 历史配置：`configs/model_optimization/axis_calibration_v1.json`
- 历史配置 SHA-256：`888d18df13163ecc294fa2ec91ee429f5e54804ab9282c076da728962ebeb9f0`
- 历史审计目录：`docs/audit/wp10_6_axis_calibration_20261229T143916Z`
- 历史 Acceptance SHA-256：`1781d93acd454d747912e835ec8d0220d24be609fa427b3007b9bfb8988bbbc3`
- 历史 Result SHA-256：`266e62750548c1db2f3c1c2d3c46453d07056be409a49840c2a02f4285eff6e4`

历史 v1 配置、报告、Acceptance、Manifest 和 SHA256SUMS 均保留原样，未被覆盖。

## 重新冻结的源变化

冻结对象：`scripts/calibrate_axis_ocr.py`

- v1 冻结 SHA-256：`d73159b0919f9e924c58e1b5654d79ec392880a731e12ac2aa2cc93802a5aff6`
- v2 冻结 SHA-256：`17d201cdbf5cba7212020c48733df1ed3a0d685fb4a9e3b8bbc877fae01cc687`

变化内容为 OCR 轴校准脚本的鲁棒映射、两刻度端点证书、log 轴条件、稳定拟合和拒绝逻辑。该变化已由本轮 WP10.6 v1 回放、故障控制和独立基准约束重新验证。

## 验证边界

- 本次变化只构成 WP10.6 新数据/代码版本冻结，不构成科学准确性通过。
- `model_promotion_allowed=false`。
- `scientific_validation_complete=false`。
- `release_ready=false`。
- `wp10_7_started=false`。

历史 v1 审计继续保留其原始 `sources` 哈希；在当前工作树上对 v1 重新执行逐文件 source 校验时，`scripts/calibrate_axis_ocr.py` 出现 SHA 差异是预期结果，因为当前活动源已是 v2 冻结版本。
