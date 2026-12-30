# WP10.9.3 BandGap 分组切分审计

生成时间：`2026-12-29T19:23:28+00:00`。本阶段只建立内部切分设计，不训练模型。

- 训练样本 `13658`，化学体系 `10798`。
- 分配摘要：`c84b52a1159b281a3526dd33e5a5c5beb882903e0cad8b00e4072d9998e760fc`。
- 稀有体系 `< 5` 条：`10721` 个，共 `13240` 条样本。
- 稀有体系分布：`{'size_1': 8843, 'size_2': 1380, 'size_3_to_4': 498, 'size_5_or_more': 77}`。

## 主切分

| 集合 | 样本 | 化学体系 | 均值 eV | P25 eV | P75 eV | 最大 eV |
|---|---:|---:|---:|---:|---:|---:|
| train | 9560 | 7556 | 2.4532 | 1.1600 | 3.5300 | 9.7200 |
| validation | 2049 | 1621 | 2.5115 | 1.2300 | 3.6200 | 8.1300 |
| internal_test | 2049 | 1621 | 2.5129 | 1.1800 | 3.6700 | 11.7300 |

## 分组 CV

| 折 | 样本 | 化学体系 | 均值 eV | 最大 eV |
|---|---:|---:|---:|---:|
| fold_1 | 2732 | 2160 | 2.4796 | 9.3400 |
| fold_2 | 2732 | 2160 | 2.4976 | 8.3100 |
| fold_3 | 2732 | 2160 | 2.4392 | 11.7300 |
| fold_4 | 2731 | 2159 | 2.4236 | 8.7200 |
| fold_5 | 2731 | 2159 | 2.5148 | 8.1500 |

## 泄漏检查

- 主切分 `chemical_system_primary`：重叠 `0`。
- 主切分 `exact_formula_primary`：重叠 `0`。
- 主切分 `legacy_mpid_primary`：重叠 `0`。
- 分组 CV `chemical_system_cv`：重叠 `0`。
- 分组 CV `exact_formula_cv`：重叠 `0`。

## 稀有体系示例

| 化学体系 | 样本数 | 所属主集合 |
|---|---:|---|
| `Al-H-O-S` | 4 | `train` |
| `As-Ba-O` | 4 | `train` |
| `As-Ca-Ga` | 4 | `train` |
| `As-Cl-O-Pb` | 4 | `validation` |
| `As-F-I` | 4 | `internal_test` |
| `As-Ga-Sr` | 4 | `internal_test` |
| `As-H-K-O` | 4 | `train` |
| `As-K` | 4 | `train` |
| `As-K-Se` | 4 | `train` |
| `As-K-Sn` | 4 | `train` |
| `As-Na-O` | 4 | `train` |
| `Au-Cs-O` | 4 | `internal_test` |
| `Au-K-Se` | 4 | `train` |
| `B-Ba-Na-O` | 4 | `validation` |
| `B-Ba-O` | 4 | `validation` |
| `B-Cs-O` | 4 | `train` |
| `B-K-O` | 4 | `train` |
| `B-K-O-S` | 4 | `train` |
| `B-Na-Se` | 4 | `train` |
| `B-O-Rb` | 4 | `train` |
| `B-O-Sr` | 4 | `train` |
| `B-O-Tl` | 4 | `train` |
| `B-Rb-S` | 4 | `train` |
| `Ba-Ga-S` | 4 | `train` |
| `Ba-Ge-O` | 4 | `train` |

结论：主切分和 5 折 CV 无化学体系、精确化学式或 mpid 交叉重叠，可作为内部设计；但小体系比例高，且没有新的独立外部测试集，不能宣称已完成可靠跨体系泛化评测。
