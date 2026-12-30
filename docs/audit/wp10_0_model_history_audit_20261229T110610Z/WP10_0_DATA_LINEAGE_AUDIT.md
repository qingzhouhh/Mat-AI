# WP10.0 数据血缘审计

生成时间：`2026-12-29T11:06:13+00:00`  
本报告只读核对现有摘要、清单文件、划分和哈希，不覆盖任何数据或历史验收报告。

## 数据清单

| 数据集 | 版本/生成器 | 规模 | 完整性/边界 |
| --- | --- | --- | --- |
| MatCurvs L1 | stage4-v1 | 204 panels / 455 curves | digest match=True |
| MatCurvs L1 splits | stage4-v1 | {'holdout': 90, 'train': 91, 'val': 23} | holdout_locked=True |
| Synthetic charts | synthetic-chart-generator-v2 / seed 42 | 12000 charts / 44723 curves | digest match=True |
| BandGap | existing test split | 13658 train / 3415 test | license=review_required |

## 当前治理数据：MatCurvs L1 `stage4-v1`

- 目录：`data/governance/matcurvs_l1_stage4_v1`
- 样本/曲线：204 / 455；划分：Train 91、Validation 23、Holdout 90（历史报告计数）。
- Holdout 分组数：`72`，锁定值：`True`。
- dataset digest 复核：`True`；所有声明文件哈希复核：`True`。
- 可发布标记：`False`；许可状态为 access-controlled，当前不能当作公开可再分发数据。
- 质量：`{'A': 204}`；审核：`{'approved': 204}`。
- 重复：精确重复组 `0`，近重复组 `1`；候选训练快照中的跨 split 重复被隔离，而不是改写源划分。

标注任务分布：

| task label | 样本数 |
| --- | --- |
| calibration | 175 |
| foreground | 204 |
| instance | 204 |
| real_coordinates | 204 |
| trajectory | 204 |

当前没有 `legend` 和 `ocr` 任务标签；这两个任务不能从现有 Manifest 直接训练。

## Synthetic 训练数据

- 12,000 张图、44,723 条曲线、125,446 个文件，12 个场景，seed `42`。
- generator：`synthetic-chart-generator-v2`。
- 独立 digest 复核：`True`；数据清单哈希复核：`True`。
- 候选 v3 使用的是按场景轮询抽取的 2,000 张子集，快照记录了抽取策略和样本哈希。
- 这是历史训练合成数据，和 WP9.2 的 45 样本独立参考 Benchmark 是两个对象，不能混写。

## 旧实例清单

| 旧实例清单 | Schema | 各 split panel 数 | 有统一 dataset_digest |
| --- | --- | --- | --- |
| l1_instance_v1 | instance-v1 | {'train': 93, 'val': 20, 'hold': 88} | 否 |
| l1_instance_v2 | instance-v1 | {'train': 94, 'val': 20, 'hold': 89} | 否 |
| l1_instance_v3_overlap_ignore | instance-v2-overlap-ignore | {'train': 94, 'val': 20, 'hold': 89} | 否 |

这些旧清单早于统一 `stage4-v1` 治理，Schema、划分和字段并不完全一致；审计中不把它们当作当前治理数据，也不据此重新训练。

## BandGap 数据

- 来源标记：`data/datasets/bandgap_train.parquet (Materials Project via HF-Mirror)`。
- 数据许可状态：`review_required`；不能把历史服务可用等同于可再分发或可正式训练。
- 训练/测试展开样本数：13658 / 3415；当前文件 SHA-256 与历史审计报告分别匹配：True / True。
- 重叠：{'mpid_count': 0, 'formula_count': 1}。共享化学式可能对应不同 mp-id/晶型，只能作为 warning，不能直接判成泄漏。
- 现有测试文件是历史独立测试切分，不是 WP10 新锁定的 Holdout。

## 划分和复用边界

- WP9.2 的三层 Reference Benchmark 与 MatCurvs 训练数据是独立对象。
- 历史 Round 2 Holdout 已被消耗，禁止复用、调参或晋级。
- Stage 4 的多项历史候选已在锁定 Holdout 上评估过；WP10 新候选不应在这份已用于历史决策的集合上调参。
- Axis 报告在坐标问题定位后只能作诊断，不应当作正式晋级证据。
- WP10.0 没有修改 Holdout、数据版本或任何历史报告。
