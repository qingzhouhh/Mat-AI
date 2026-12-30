# WP10.8 BandGap 数据与验证缺口

## 1. 许可和版本不足

- 本地 BandGap train/test 的许可状态仍是 `review_required`；Materials Project 的训练权限仍是 `pending_review`；模型资产许可为 `UNVERIFIED`。
- 模型记录的训练数据集为 `vinven7/materials-bandgap-prediction`，但没有固定上游 revision、原始 MP 数据库版本、字段抽取脚本指纹或分 split 脚本证据。
- 在许可与版本约束确认前，不得把本地数据重新用于训练、发布模型或扩大使用范围。

## 2. 现有测试集不是独立分组集

- 现有测试集与训练集共享 `1025` 个化学体系；测试集中共享体系的行数为 `1185`。
- 有 `1` 个完全相同的化学式跨集合出现；不同旧 `mpid` 的标签可能不同。
- 需要重新冻结一个按化学体系隔离的 Train/Validation/Test 或分组 CV 方案，并记录生成脚本、随机种子和哈希；不能复用历史 Holdout 或调参。

## 3. 结构感知数据缺口

- 当前 BandGap 切分列只有 `completion, formula, mpid, prompt`，没有结构对象；不能据此训练 CGCNN/MEGNet。
- 本地 MP Summary 有 `163211` 条结构，但现有 legacy `mpid` 与当前 `mp-*` ID 精确交集为 `0`；公式匹配有 `3774` 个歧义化学式。仅凭化学式匹配不能证明晶体结构或标签身份一致。
- 需要建立可审计的结构-标签配对表，记录材料 ID、数据库版本、结构哈希、目标字段、DFT 泛函、去重键和来源许可；或者在一个许可明确的独立数据源（例如已审查的 JARVIS-DFT 3D）上重新建立训练目标，不能把不同泛函标签混在一起。

## 4. 数据和特征质量缺口

- Prompt 声称带隙在 `[0, 8]`，但真实训练/测试标签分别有超出范围的值，包括高值异常样本；需要确认数据清洗规则和异常值处理。
- 训练/测试含不支持的 `Ac/Np/Pa/Pu` 元素；当前 `featurize()` 将其计入原子数/元素数，却在元素统计量中忽略，且对 He/Ne/Ar 的电负性 0 值静默替换为 2.0。应改为显式支持表、缺失标记或拒绝/弃权，不应静默生成特征。
- 同一化学式可对应多个 `mpid` 和不同带隙；需要明确晶型和多态材料的目标聚合规则，避免把化学式层面的重复误当成同一标签。

## 5. 候选比较缺口

- 当前环境缺少：lightgbm, torch_geometric, xgboost；本轮没有安装依赖。
- XGBoost、LightGBM 等 composition-only 候选需要在同一许可、同一化学体系切分和同一目标域下比较；CGCNN/MEGNet 还需要同一批结构配对数据，不能与无结构的旧模型直接比分数。
- 候选训练前必须先设定可接受的误差门槛、分组最坏误差/覆盖率、校准和弃权规则；不能只因 R² 或 MAE 略有变化就晋级。

## 6. 当前决定

- `defer_training_until_data_governance_and_group_split_ready`；`training_executed=false`、`model_promotion_allowed=false`、`release_ready=false`、`wp10_9_started=false`。
