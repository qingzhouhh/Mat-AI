# WP10.2 优化优先级

生成时间：`2026-12-29T12:23:22+00:00`  
状态：`planning_complete`  
优先级内容摘要：`6a2b2022ca991b2771eb1ac1f4605190455240fda23bd2aef73bf21ff53e5acf`  
Candidate Baseline：`docs/audit/wp10_1_baseline_freeze_20261229T114328Z/WP10_1_BASELINE_FREEZE.json`  
Candidate Baseline digest：`916d5f3f9a94e3377bc7101e087675d763442415539e472ce51d3753f146bb87`  

## 范围与边界

本轮只依据冻结的 WP10.1 Baseline、WP9 错误传播、Stage 4 历史任务报告、治理数据清单和 WP9.2 冻结参考基准，生成优化优先级。它不训练模型、不执行推理、不启动服务、不下载数据、不修改权重/数据/Holdout，也不创建正式 Release Manifest。

排序分数是人工可复核的规划分数，不是统计概率。任何候选都必须同时通过对应硬门禁；不能因为单项指标上升就晋级。

## 先看结论

| 排名 | 级别 | 优先级 | 规划分 | 覆盖重点 |
| --- | --- | --- | --- | --- |
| 1 | P1 | `instance_separation` | 84.61 | instance_separation |
| 2 | P1 | `curve_count_and_auto_k` | 84.18 | curve_count |
| 3 | P2 | `trajectory_continuity_false_merge_false_split` | 74.86 | trajectory_continuity, false_merge, false_split |
| 4 | P2 | `foreground_precision_hard_subsets` | 71.16 | instance_separation, false_merge, false_split |
| 5 | P3 | `axis_calibration_and_tick_coverage` | 64.35 | axis_calibration |
| 6 | P4 | `legend_binding_groundwork` | 37.19 | legend_binding |
| 7 | P4 | `numeric_recovery_composite` | 32.0 | numeric_recovery |
| 8 | P4 | `evidence_fusion_governance_first` | 31.5 | — |

| 重点 | 归入优先级 | 排名 | 已覆盖 |
| --- | --- | --- | --- |
| Instance Separation | `instance_separation` | 1 | True |
| False Merge | `trajectory_continuity_false_merge_false_split` | 3 | True |
| False Split | `trajectory_continuity_false_merge_false_split` | 3 | True |
| Curve Count | `curve_count_and_auto_k` | 2 | True |
| Trajectory Continuity | `trajectory_continuity_false_merge_false_split` | 3 | True |
| Legend Binding | `legend_binding_groundwork` | 6 | True |
| Axis Calibration | `axis_calibration_and_tick_coverage` | 5 | True |
| Numeric Recovery | `numeric_recovery_composite` | 7 | True |

## 关键证据

### WP9 错误传播

- Auto-K Exact Count：`55` / `90` 面板；计数错误 `35` 个。
- Auto-K Panel LR@0.5：`0.6051851851851852`；Mean matched IoU：`0.543863815436916`。
- 计数方向：exact `55` 面板，over `27` 面板，under `8` 面板。
- Exact 与 Over 的 Panel LR@0.5 差值：`0.468934`。
- Oracle-K 与 Auto-K 的 Panel LR@0.5 差值：`0.094815`。

### 数据与参考基准

- 治理 MatCurvs 数据：`stage4-v1`，`204` 样本，`455` 曲线，split=`{'holdout': 90, 'train': 91, 'val': 23}`。
- 治理 legend 标签：`0`；OCR 标签：`0`。
- WP9.2 Synthetic：`45` 样本 / `154` 曲线，split=`{'test': 6, 'train': 27, 'validation': 12}`；允许范围仅限生成域内的 scoped benchmark。
- WP9.2 External：`{'admitted_total': 48, 'jarvis_numeric_properties': 24, 'materials_project': 0, 'starrydata2_numeric_curves': 24}`；claim ceiling=`agreement_only`。
- WP9.2 Real-world：materialized=`False`；Human Gold：materialized=`False`。
- Evidence Fusion：eligible_for_training=`False`；eligible_for_holdout_evaluation=`False`。
- 历史 Round 2 Holdout：未复用；Stage 4 Holdout：未作为 WP10 新调参/晋级集。

## 逐项优先级

### 1. Instance Separation（实例分离） (`instance_separation`)

- 规划分：`84.61` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.3`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Baseline embedding LR@0.5 remains low and the v2 candidate improves centerline F1 while worsening instance matching and all available hard subsets.
- 影响路径：foreground masks -> instance separation -> false merge/split；instance separation -> curve count -> trajectory continuity；instance separation -> axis-constrained numeric recovery
- 建议动作：In WP10.3, define a controlled Train/Validation experiment and side-effect guard first; do not train or promote until separate authorization.
- 证据：
  - `task_evidence:embedding_baseline` (`data/model_optimization_pilot/embedding_baseline_holdout_v1.json`): Oracle-K embedding LR@0.5=0.335370; mean matched IoU=0.35724880427190914.
  - `task_evidence:embedding_candidate_v2` (`data/model_optimization_pilot/embedding_candidate_v2_holdout.json`): Candidate v2 embedding LR@0.5=0.310000, a 0.025370 absolute regression; centerline F1 0.2522513472811892 -> 0.2615764185449997.
  - `task_evidence:embedding_hard_subsets` (`data/model_optimization_pilot/embedding_candidate_v2_holdout.json`): 3/3 available hard subsets regressed on embedding LR@0.5.
- 必须同时看的指标/门禁：
  - Report embedding LR@0.5/0.6/0.7, instance F1, pair accuracy and matched IoU together
  - Do not accept a candidate that improves mean metrics while regressing crossing, crowded, or long-curve subsets
  - False merge and false split must stay within the locked baseline guard
  - Report latency and coordinate-space changes with the comparison
- 副作用与阻断：
  - False merge may rise when separation score is forced upward
  - Centerline F1 can improve while instance LR and matched IoU regress
  - Dense, crossing, and long-curve subsets must be reported separately
  - 阻断：Historical Stage 4 Holdout was already consumed and cannot be reused for WP10 selection or promotion
  - 阻断：Formal Human Gold remains unmaterialized; frozen synthetic results are scoped benchmark results only

### 2. Curve Count / Auto-K 过计数治理 (`curve_count_and_auto_k`)

- 规划分：`84.18` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.4`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Auto-K misses 35/90 historical panels and over-count panels have a substantially lower Panel LR@0.5 than exact-count panels.
- 影响路径：over-count -> extra candidate instances -> unmatched/fragmented curves；curve count -> panel-level matching loss；under-count -> merged/dropped trajectories -> numeric point loss
- 建议动作：In WP10.4, prototype deterministic count guards on permitted Validation data and require exact-K/ECE non-regression before any later independent evaluation.
- 证据：
  - `wp9_error_propagation` (`data/reports/stage1_matcurvs/error_propagation_baseline.json`): Exact-count panels=55/90; count-error panels=35 (38.9%).
  - `wp9_error_propagation` (`data/reports/stage1_matcurvs/error_propagation_baseline.json`): Exact-count Panel LR@0.5 exceeds over-count Panel LR@0.5 by 0.468934; over-count direction has 27 panels.
  - `task_evidence:curve_count` (`data/model_optimization_pilot/curve_count_candidate_v1_holdout.json`): Ridge candidate exact-K 50.000% -> 36.667%, MAE 0.7666666666666667 -> 0.8222222222222222, ECE 0.22292555555555554 -> 0.3040693793988918.
- 必须同时看的指标/门禁：
  - Exact-K, MAE and ECE must be reported together; Within-1 is secondary only
  - Over-count and under-count rates must be reported separately
  - Coverage and abstention must remain separate from accuracy
  - Use Train/Validation selection and do not reuse the historical Stage 4 Holdout
- 副作用与阻断：
  - Raising Within-1 while reducing Exact-K and worsening ECE is not an improvement
  - Aggressive filtering can increase under-count and delete short real curves
  - Count calibration can hide errors if abstain/missing predictions are scored as correct
  - 阻断：No new locked independent Holdout exists for count promotion
  - 阻断：Historical WP9 count-error bins are diagnostic and cannot be reused as a new test set

### 3. Trajectory Continuity / False Merge / False Split 联合治理 (`trajectory_continuity_false_merge_false_split`)

- 规划分：`74.86` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.4`；当前只做排序，未执行实验或训练。
- 当前瓶颈：The baseline false-split rate is high. The strong v1 candidate reduces splits and raises LR@0.5 but increases false merge several-fold.
- 影响路径：trajectory breaks -> false split -> extra curve count；different-curve linkage -> false merge -> lost instance identity；tracking continuity -> numeric point recovery and matched IoU
- 建议动作：After instance separation controls are defined, run a controlled WP10.4 false-merge guard study on permitted data; do not promote on LR@0.5 alone.
- 证据：
  - `task_evidence:tracking_baseline` (`data/model_optimization_pilot/tracking_production_baseline_holdout_v1.json`): Baseline curve LR@0.5=0.641111, false split=0.832037, false merge=0.018990, continuity=0.584660.
  - `task_evidence:tracking_candidate_v1` (`data/model_optimization_pilot/tracking_candidate_v1_holdout.json`): Candidate v1 curve LR@0.5=0.943519 and false split=0.123889, but false merge=0.071852 (2.78x baseline).
- 必须同时看的指标/门禁：
  - Curve LR@0.5/0.6/0.7, false merge, false split, continuity and matched IoU must move in a documented trade-off
  - False-merge rate must remain within a locked tolerance against the baseline
  - Pair ROC AUC alone is not a promotion gate
  - Use identical panels for paired algorithm comparisons and report latency
- 副作用与阻断：
  - Higher LR@0.5 can conceal destructive false merges
  - Aggressive fragment removal can delete legitimate short curves
  - Lower false split can be purchased by merging different curves
  - 阻断：Historical Stage 4 Holdout was already used by the historical candidate and cannot select WP10 parameters
  - 阻断：The candidate remains experimental and is not eligible for promotion

### 4. Foreground Precision / Thin-line / Hard-subset 治理 (`foreground_precision_hard_subsets`)

- 规划分：`71.16` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.3 prerequisite and WP10.4 guard`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Foreground metrics are far below saturation and both historical candidates miss the 2 percentage-point IoU gate; the higher-recall candidate also raises background false positives.
- 影响路径：foreground misses -> lost curve pixels -> reduced recall；foreground false positives -> spurious instances -> false split/merge；thin-line handling -> dense and faint curve recovery
- 建议动作：Keep foreground as an upstream guard in WP10.3/WP10.4; only test controlled hard-subset changes after WP10.3 defines the instance-separation contract.
- 证据：
  - `task_evidence:foreground` (`data/model_optimization_pilot/foreground_candidate_holdout_v3_synth2000.json`): Baseline IoU=0.440744; candidates v2/v3 IoU=0.453493/0.452852; best gain=0.012749, below the historical 0.02 gate.
  - `task_evidence:foreground` (`data/model_optimization_pilot/foreground_candidate_holdout_v3_synth2000.json`): Candidate v3 thin-line recall=0.8176719551890553 but background false positive=0.031631 vs baseline 0.027680.
- 必须同时看的指标/门禁：
  - Report IoU, precision, recall, thin-line recall and background false positive together
  - Evaluate all, crossing, crowded, long-curve and thin-line subsets
  - Use the historical 2pp IoU gate as a comparison threshold, not as release approval
  - Do not train on the frozen WP9.2 evaluation benchmark
- 副作用与阻断：
  - Higher recall can increase background false positives and downstream false splits
  - Thin-line recall gains can come from a thicker mask that changes IoU
  - Synthetic additions can overfit a generator family if scenario coverage is not frozen
  - 阻断：Historical Stage 4 Holdout is exhausted for new selection
  - 阻断：No new independent image-level Holdout or Human Gold is available

### 5. Axis Calibration / Tick Detection / 覆盖治理 (`axis_calibration_and_tick_coverage`)

- 规划分：`64.35` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.6`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Axis geometry is strong, but strict tick F1, tick truth coverage and y-axis evidence coverage are insufficient for general quantitative claims.
- 影响路径：axis/tick detection -> coordinate mapping -> numeric recovery；weak y-axis truth -> uncertain y mapping -> unsafe quantitative formula
- 建议动作：In WP10.6, first expand governed tick evidence and define fail-closed mapping status; do not tune against the diagnostic Holdout.
- 证据：
  - `task_evidence:axis_calibration` (`data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json`): Strict tick F1=0.626866, tick truth coverage=0.606557, y tick coverage=0.213115.
  - `task_evidence:axis_calibration` (`data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json`): y normalized error mean=0.085490 and median=0.004022; x/y calibrated rates=0.983607/1.000000.
- 必须同时看的指标/门禁：
  - Report axis F1, strict tick F1, tick truth coverage, calibration status, mean/median/p90 error and abstention
  - Mapping must fail closed when scale, ticks or unit evidence is unstable
  - Do not promote on calibrated-rate alone
  - Evaluate x and y separately; sparse y evidence cannot justify a general y claim
- 副作用与阻断：
  - A high tick recall can include unannotated/duplicate ticks
  - A forced mapping can create plausible-looking but wrong numeric coordinates
  - A small number of extreme y errors can dominate mean error
  - 阻断：The Stage 4 coordinate Holdout is diagnostic after prior problem debugging
  - 阻断：Valid y tick evidence remains sparse and is not a formal independent promotion set

### 6. Legend Binding：先补治理真值，再谈模型优化 (`legend_binding_groundwork`)

- 规划分：`37.19` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.5`；当前只做排序，未执行实验或训练。
- 当前瓶颈：There are no governed legend labels in the MatCurvs dataset. The frozen synthetic benchmark can support scoped evaluation design but cannot substitute for real-paper training truth.
- 影响路径：legend style/text -> curve identity binding -> material/sample semantic label；missing binding -> unlabeled curves -> weaker scientific interpretation
- 建议动作：Treat WP10.5 as data-governance groundwork only for now: define annotation fields and an abstention contract before any training request.
- 证据：
  - `governed_dataset_manifest` (`data/governance/matcurvs_l1_stage4_v1/label_manifest.jsonl`): Governed dataset has 0 legend task labels across 204 samples.
  - `wp9_reference_benchmark` (`data/benchmarks/wp9-independent-reference-v1/synthetic/manifest.json`): Frozen synthetic benchmark contains legend truth for 41/45 samples; this is evaluation reference data, not real-paper training truth.
- 必须同时看的指标/门禁：
  - No Legend Binding accuracy may be reported from synthetic-only labels as Human Gold
  - No model training until governed labels have sample/image/annotation hashes and paper-group splits
  - Unsupported bindings must abstain or enter needs_review
  - Legend binding must not silently turn into a material-phase identification claim
- 副作用与阻断：
  - Color matching can confuse similar curves or multiple panels
  - A binding can be semantically plausible but unsupported by image evidence
  - Synthetic legend style coverage can overstate real-paper generalization
  - 阻断：Governed legend label count is zero
  - 阻断：Frozen WP9.2 synthetic benchmark is an evaluation reference, not a training/release dataset
  - 阻断：OCR character-level truth is also absent

### 7. Numeric Recovery：作为组合指标，不单独抢先优化 (`numeric_recovery_composite`)

- 规划分：`32.0` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.6 downstream composite`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Numeric recovery has no isolated candidate evaluation and inherits errors from every upstream layer; optimizing it in isolation would hide the error source.
- 影响路径：axis mapping + curve instance + trajectory -> numeric point recovery；any upstream merge/split/calibration error -> numeric point loss
- 建议动作：Keep numeric recovery as a composite acceptance metric after WP10.3–WP10.6; do not create a separate optimization model now.
- 证据：
  - `governed_dataset_manifest` (`data/governance/matcurvs_l1_stage4_v1/label_manifest.jsonl`): Governed labels expose real_coordinates, but there is no separate numeric-recovery evaluation result for a current candidate.
  - `wp9_reference_benchmark` (`data/benchmarks/wp9-independent-reference-v1/real_world/manifest.json`): Real-world consistency materialized=False; no independent paired image-level numeric reference is available.
- 必须同时看的指标/门禁：
  - Report pointwise coverage, missing-point rate, MAE/RMSE and p95 separately
  - Numeric claims require applicable axis/unit coordinate space and provenance
  - Do not use Starrydata2 CSV as image segmentation, mask or legend truth
  - Do not report accuracy without an independent image-level numeric reference
- 副作用与阻断：
  - Aggregate numeric MAE can hide missing points or abstentions
  - A plausible curve can be numerically wrong because of axis or unit calibration
  - Proxy agreement must not be reported as Human Gold accuracy
  - 阻断：Real-world consistency benchmark is not materialized
  - 阻断：No independent image-level numeric ground truth is available
  - 阻断：Upstream axis, instance and tracking uncertainties remain open

### 8. Evidence Fusion：治理候选数据优先于模型训练 (`evidence_fusion_governance_first`)

- 规划分：`31.5` / 100（计划优先级，不是概率或准确率）。
- 对应阶段：`WP10.4 support only`；当前只做排序，未执行实验或训练。
- 当前瓶颈：Existing Evidence Fusion candidates are not governance-bound and cover only part of Validation and none of Holdout.
- 影响路径：governed candidate generation -> evidence fusion -> fallback selection；missing candidate coverage -> no safe model comparison
- 建议动作：Keep deterministic Evidence Fusion and schedule data regeneration as a separate governance task; do not train a ranker in WP10.2.
- 证据：
  - `task_evidence:evidence_fusion_availability` (`data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json`): eligible_for_training=False, eligible_for_holdout_evaluation=False; blocking findings=5.
- 必须同时看的指标/门禁：
  - No training until every candidate binds governance digest, sample ID and image/annotation hashes
  - No evaluation claim without complete split coverage and explicit omissions
  - Compare fusion on/off on identical paths and preserve deterministic fallback
  - Do not treat model score or trigger count as scientific correctness
- 副作用与阻断：
  - High model confidence is not evidence quality
  - Candidate ranking can amplify already-missing or mis-bound panels
  - Fusion should not hide upstream abstentions or failures
  - 阻断：Candidate dataset governance binding is missing
  - 阻断：Holdout candidate coverage is zero in the historical audit
  - 阻断：The historical candidate file cannot be reused as a WP10 training set


## 阻断项

| 阻断 ID | 状态 | 证据 |
| --- | --- | --- |
| `historical_stage4_holdout_consumed` | blocked_for_new_evaluation | WP10.1 freeze and governed dataset lock; WP9 diagnostic analysis used the same historical holdout lineage. |
| `human_gold_not_materialized` | blocked | WP9.2 manifest human_gold.materialized=false and G7 remains open. |
| `real_world_consistency_not_materialized` | blocked | real_world.status=blocked_not_materialized |
| `legend_governed_labels_missing` | blocked | governed legend_label_count=0 |
| `ocr_governed_labels_missing` | blocked | governed ocr_label_count=0 |
| `evidence_fusion_candidate_governance_missing` | blocked | eligible_for_training=False; eligible_for_holdout_evaluation=False |
| `axis_holdout_diagnostic_only` | blocked | Stage 4 axis results were used for coordinate debugging and are diagnostic, not promotion evidence. |
| `numeric_recovery_independent_reference_missing` | blocked | No independent image-level numeric recovery reference is materialized. |

## 指标与门禁原则

1. Instance Separation 必须同时看 instance/embedding 指标、false merge/split、matched IoU、hard subsets 和延迟。
2. Curve Count 必须同时看 Exact-K、MAE、ECE、over/under；Within-1 只能作辅助。
3. Tracking 必须同时看 false merge、false split、trajectory continuity 和 matched IoU；不能只看 LR@0.5。
4. Foreground 必须同时看 IoU、precision/recall、thin-line recall 和 background false positive。
5. Axis 必须同时看 strict tick F1、truth coverage、x/y 分开误差、mean/median/p90 和 fail-closed 状态；不能只看 calibrated-rate。
6. Legend Binding 没有治理真值时不得报告准确率，也不得用合成数据冒充 Human Gold。
7. Numeric Recovery 是下游组合指标，没有独立 image-level reference 时不得单独宣称准确率。
8. Evidence Fusion 必须保留 deterministic fallback；候选数据没有治理绑定和完整覆盖时不得训练。

## 已确认未执行

- `training_executed=False`
- `inference_executed=False`
- `model_promotion_allowed=False`
- `wp10_3_started=False`
- `g7_ready=False`
- `release_ready=False`
- `historical_reports_overwritten=False`

## 下一步

WP10.3 仍是建议的下一步，但必须单独授权。进入 WP10.3 前，先固定 instance separation 的实验输入、false-merge/split 与 hard-subset 门禁、以及禁止复用历史 Holdout 的检查。

## 校验

- 全部证据源存在：`True`
- WP10.1 Baseline digest 校验：`True`
- WP9.2 benchmark freeze 校验：`True`
- 八个重点全部入表：`True`
- 错误：- 无

## 停止条件

WP10.2 到此停止；不自动进入 WP10.3，不训练、不晋级、不发布。
