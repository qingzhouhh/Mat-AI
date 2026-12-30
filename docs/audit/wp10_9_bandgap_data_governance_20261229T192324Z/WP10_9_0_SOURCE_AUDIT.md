# WP10.9.0 BandGap 数据来源与历史基线复核

生成时间：`2026-12-29T19:23:28+00:00`。本阶段只读复核现有材料和冻结模型。

## 结论

- 冻结 Random Forest 可重复复现历史诊断结果：R² `0.6151`、MAE `0.7307 eV`、RMSE `1.0080 eV`。
- 样本数为 `13658` 训练、`3415` 历史测试；特征固定为 11 维成分统计。
- 历史测试不是独立 Holdout：与训练共享 `1025` 个化学体系，`1185` 条历史测试样本落在训练已出现的体系中。
- 本地数据许可状态为 `review_required` / `review_required`；Materials Project 训练权限为 `pending_review`；模型资产许可为 `UNVERIFIED`。
- 数据 revision、原切分生成器、标签计算函数和计算泛函均未记录，不能用文件名或来源提示推断。
- 本阶段不训练、不修改权重、不覆盖历史报告。

## 来源与 Schema

| 项目 | 值 |
|---|---|
| Manifest 数据源 | `vinven7/materials-bandgap-prediction` |
| 数据集 revision | `None` |
| 模型元数据来源 | `data/datasets/bandgap_train.parquet (Materials Project via HF-Mirror)` |
| 标签单位 | `eV` |
| 标签生成方法 | `not_recorded` |
| 结构列 | `False` |

## 11 维特征

`element_count`, `total_atoms`, `atomic_number_mean`, `atomic_number_std`, `atomic_number_min`, `atomic_number_max`, `electronegativity_mean`, `electronegativity_std`, `electronegativity_min`, `electronegativity_max`, `atomic_mass_mean`

实现文件：`agent/featurize.py`，SHA-256 `d1e1b871b237e84736d1531bad3edfe0978468d7a500a92f594a429b6c29a946`。旧实现遇到不支持元素会忽略数值统计，但仍计入元素数和总原子数；He/Ne/Ar 的电负性 0 会被静默替换为 2.0。

## 许可门禁

- 本地数据许可不是批准：`review_required`。
- Materials Project 训练权限仍待审；模型权重许可为 `UNVERIFIED`。
- 历史指标可复现不等于许可批准，也不等于获得新的训练授权。
