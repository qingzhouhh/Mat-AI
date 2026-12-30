# WP10.10.0 基线冻结报告

- 分支：`main`
- HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`
- 当前既有工作区变更条目数：`316`（完整保留）
- WP10.8 冻结制品：`7` 项，哈希一致：`True`
- WP10.9 冻结制品验证：`True`
- 冻结模型、元数据、旧特征实现和数据文件指纹一致：`True`

本阶段只读读取现有 Git、模型、数据、代码和历史审计证据。工作区中此前已有的大量修改与未跟踪文件全部保留，未执行清理、覆盖或 Git 写操作。历史 WP10.8/WP10.9 文件未修改。

## 指纹

- `models/band_gap_rf.pkl`：`f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e`
- `models/band_gap_meta.json`：`fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907`
- `agent/featurize.py`：`d1e1b871b237e84736d1531bad3edfe0978468d7a500a92f594a429b6c29a946`
- `model_services/bandgap.py`：`f204b83c6e81d95ab390aca4e9b49e8809a3d8c3703ddf4b5e8a4b6763b49430`
- `data/datasets/bandgap_train.parquet`：`fce7d7d25cac538b67589a28c29f91796d8a9e2727fc4118692c79ef50c6dc87`
- `data/datasets/bandgap_test.parquet`：`1e5918ef22f9af45a3f1101ab66fd8ca3d4dcaa53c51a01dda41582eafa1501a`

## 新路线声明

路线 A 只增加 BandGap 调用前输入 Guard 与兼容包装，不训练或替换 RF。路线 B 只准备结构候选关联、方法隔离和未来数据 Schema，不训练结构模型、不自动确认结构配对。
