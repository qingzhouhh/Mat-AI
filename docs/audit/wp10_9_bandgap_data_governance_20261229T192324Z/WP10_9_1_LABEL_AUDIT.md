# WP10.9.1 BandGap 标签治理审计

生成时间：`2026-12-29T19:23:28+00:00`。所有标签保持原值，未裁剪、未删除。

## 标签分布

| 集合 | 数量 | 最小值 eV | 中位数 eV | 最大值 eV | >8 eV |
|---|---:|---:|---:|---:|---:|
| train | 13658 | 0.0000 | 2.2700 | 11.7300 | 10 |
| historical_test | 3415 | 0.0000 | 2.2500 | 17.6400 | 5 |

## 审核队列

- 队列共 `19` 条，全部为 `needs_review`。
- 原因计数：`{'above_prompt_declared_maximum_8_ev': 15, 'duplicate_formula_target_conflict': 4}`。
- 越界标签不得自动裁剪；保留原文件并在批准的训练资格掩码中暂不纳入，直至人工决定。
- 同化学式不同目标可能是多晶型差异，也可能是标签问题，必须基于结构/来源证据处置。

| sample_id | 标签 eV | 原因 | 状态 |
|---|---:|---|---|
| `historical_test:19364` | 8.2500 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `historical_test:23182` | 8.0700 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `historical_test:2732` | 8.0400 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `historical_test:27594` | 8.0400 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `historical_test:6476` | 17.6400 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:14932` | 8.0800 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:20471` | 8.0500 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:20667` | 8.1500 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:20954` | 1.0500 | `duplicate_formula_target_conflict` | `needs_review` |
| `train:22518` | 2.2800 | `duplicate_formula_target_conflict` | `needs_review` |
| `train:22888` | 9.7200 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:23903` | 8.5100 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:28749` | 8.3100 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:28824` | 9.3400 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:31101` | 8.7200 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:32455` | 8.1300 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:3662` | 1.1900 | `duplicate_formula_target_conflict` | `needs_review` |
| `train:5894` | 11.7300 | `above_prompt_declared_maximum_8_ev` | `needs_review` |
| `train:9813` | 2.5600 | `duplicate_formula_target_conflict` | `needs_review` |

## 结论

标签域与 Prompt 声明不一致，且异常尚未人工审核，因此标签门禁未通过。
