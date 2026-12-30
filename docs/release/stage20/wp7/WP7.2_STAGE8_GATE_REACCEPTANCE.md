# WP7.2 Stage 8 三项门禁重新验收

本报告把 Stage 8 的三项发布门禁重新绑定到 WP7.1 候选。门禁结论按当前证据计算，不沿用历史 WP3 结论。

- Candidate ID：`rc-20261229T065704Z-f2dc0b77d924`
- Candidate Digest：`c5b86dc58f18a01192347a187b6ba29e5f7257e1a4dfc792c81adef8c5ef8952`
- 工作区干净：否
- 关闭门禁：0/3
- `release_ready`：否

## 门禁结果

| 门禁 | 状态 | 可关闭 | 主要阻断 |
| --- | --- | --- | --- |
| `current_release_audit` | `needs_review` | 否 | `candidate_snapshot_dirty`, `current_working_tree_dirty`, `required_model_fingerprints_incomplete`, `required_data_manifests_incomplete`, `data_access_not_authorized_for_release`, `runtime_configuration_not_release_bound` 等 11 项 |
| `evidence_fusion_live_holdout` | `requires_live_dataset` | 否 | `independent_holdout_manifest_missing`, `independent_holdout_evaluation_report_missing`, `stage8_evidence_fusion_report_not_verified`, `matcurvs_candidate_not_holdout_eligible`, `independent_holdout_candidates_missing`, `starrydata2_numeric_curves_not_image_ground_truth` 等 8 项 |
| `rollback_validation` | `needs_review` | 否 | `wp4_real_rollback_report_missing`, `formal_release_manifest_missing`, `previous_stable_release_missing`, `real_rollback_not_verified`, `stage19_fixture_is_not_real_rollback` |

## 下一步

### `current_release_audit`

- 整理并提交候选源码后，重新生成非正式候选清单。
- 为全部必需模型生成并核对文件 SHA-256；目录型模型需要逐文件清单。
- 完成数据内容摘要、数据 Manifest 与生产访问授权绑定。
- 记录实际运行配置、安装环境与候选服务实例指纹。
- 在候选版本上重新执行并保存测试、E2E、Trace、故障注入和安全扫描结果。
- 全部强制门禁关闭并取得人工批准后，再创建正式 Release Manifest。

### `evidence_fusion_live_holdout`

- 建立与 MatCurvs Train、Validation 和锁定 Holdout 按论文组隔离的独立 Evidence Fusion 数据集。
- 为独立数据集绑定人工真值、样本来源、数据授权和不可变 Manifest SHA-256。
- 补齐 Train、Validation 和 Holdout 的候选覆盖，并将候选集绑定到治理摘要。
- 在独立环境执行 Evidence Fusion 评测，保存逐样本预测、指标和评测命令。
- 门禁关闭前继续保持生产链路使用确定性基线规则，不使用 MatCurvs 锁定 Holdout 或 Starrydata2 数值曲线替代图像级真值。

### `rollback_validation`

- 识别可追溯的上一稳定版本及其 Git Commit、模型 SHA-256、配置和数据 Manifest。
- 在独立目录、独立端口和隔离数据环境部署当前候选版本。
- 执行版本切换、回滚、恢复和 API/MCP 健康检查，保存部署日志、切换日志、Trace ID 和最终版本指纹。
- 生产回滚必须单独授权；未授权时只允许隔离环境验证。

## 边界

- 不创建正式 Release Manifest。
- 不解锁或运行 MatCurvs Holdout。
- 不把临时回滚演练或历史报告表述为真实生产回滚。
- 不因工作区脏或授权缺失而把门禁标为已验证。
