# WP9.2 许可与使用权限审计

## 来源权限矩阵

| 来源 | 许可状态 | 评估权限 | Benchmark 准入 |
| --- | --- | --- | --- |
| starrydata2 | verified_cc_by_4_0 | allowed_with_conditions | admitted_numeric_reference |
| jarvis | verified_cc_by_4_0 | allowed_with_conditions | admitted_numeric_reference |
| materials_project | pending_review | pending_review | blocked_license |

## 处理规则

- Materials Project 的许可和评估权限仍为 `pending_review`，因此只保留本地元数据审计，不纳入正式参考记录。
- Starrydata2 官方元数据与曲线 CSV 可按 CC BY 4.0 用于数值 Agreement；原论文图片和独立标注不在该许可自动扩展范围内。
- JARVIS-DFT 3D 数值表可按 CC BY 4.0 使用明确字段；`ehull` 单位冲突仍为 `pending_review`，本基准不采用该字段。
- 未确认来源一律 fail-closed；下载权限、训练权限、评估权限和再分发权限分开判断。
