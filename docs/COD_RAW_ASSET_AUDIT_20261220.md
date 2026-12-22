# COD 原始数据资产审计（2026-12-20）

本审计只检查本地已有文件，不联网、不改写原始数据，也不把未经确认的来源或许可证当成事实。

## 1. 结论先行

| 资产 | 实际内容 | 可用于 | 不能用于 |
| --- | --- | --- | --- |
| `data/datasets/cod/COD_xrd_patterns_1000.pt` | 1000×4500 `float32` 已归一化强度矩阵，1000 个唯一 CIF 文件名 | 后续 XRD 图案匹配/预训练候选资产 | 直接当作已完成 2θ 标定的曲线库、物相鉴定或定量计算结果 |
| `data/datasets/cod/crystallography_dict.json` | 44,580 行合法 JSONL，每行仅含 `ru/en` 段落翻译 | 俄英术语/描述候选挖掘、带来源的 RAG 语料 | 当作结构化晶体学词典、COD 全量 CIF 清单、已确认许可证数据或生产物相库 |

两个文件来自 Hugging Face 镜像记录，本地没有找到明确的上游许可证文件。用于训练、再分发或对外服务前，必须补齐上游来源、许可证和引用信息。

## 2. `COD_xrd_patterns_1000.pt` 实测

- 路径：`data/datasets/cod/COD_xrd_patterns_1000.pt`
- 文件大小：18,021,141 bytes（约 18 MB）
- SHA-256：`3a7be9751573c899e1de443c7500383432e81071ea3142b133bde1323204136c`
- 加载方式：`torch.load(path, map_location="cpu", weights_only=True)`
- 顶层类型：`dict`
- 键：`patterns`、`filenames`
- `patterns`：`torch.Tensor`，shape `[1000, 4500]`，`float32`
- `filenames`：1000 个唯一名称，全部为 `.cif` 文件名
- 数值统计：
  - 4,500,000 / 4,500,000 个值均为有限数；
  - min `0.0`，max `1.0`；
  - mean `0.0024997057933851354`，std `0.026137392246869666`；
  - 负值 `0` 个，大于 1 的值 `0` 个；
  - 9 行为全零常量行，索引为 `20, 159, 211, 212, 225, 532, 801, 813, 956`。
- 缺失的关键元数据：没有内嵌 `x`、`two_theta`、`step`、`axis`、`metadata` 等字段，也没有 2θ 范围、步长、仪器或归一化方法说明。

因此，该文件只能描述为“1000 条已归一化的强度矩阵”，不能直接描述为“1000 条已标定真实 2θ 的 XRD 曲线”。在补做统一的 2θ 网格和归一化来源审计前，不应拿它输出 d-spacing、物相结论、Rietveld 指标或跨数据集强度比较。

## 3. `crystallography_dict.json` 实测

- 路径：`data/datasets/cod/crystallography_dict.json`
- 文件大小：21,107,101 bytes（约 21 MB）
- SHA-256：`595bb230b676f03bc9ac92c5b696804cad4cc7a832ad915aeb0b9ead06ae5892`
- 实际格式：JSON Lines，不是单个 JSON 数组
- 行数：44,580；44,580 行均为合法 JSON
- 每行结构：仅包含 `{"translation": {"ru": "...", "en": "..."}}`
- 完整性：44,580 行的 `ru` 和 `en` 均非空；没有 COD 编号、晶胞、空间群、衍射峰或额外元数据字段
- 内容特征：英文长度中位数 144 字符、P90 265、最长 1783；内容包含论文摘要、实验描述和技术段落，不只是短期术语表。例如首条是 `STRUCTURE OF INORGANIC COMPOUNDS`，后续包含完整矿物/晶体学描述和长段落翻译。

现有 `scripts/prepare_cod.py` 用关键词正则最多抽取 400 条写入 `data/literature/cod-crystallography-glossary.md`。该文件当前为 2,404 行、229,880 bytes，属于筛选后的俄英对照 RAG 片段；它不覆盖完整 44,580 行，也不代表已完成许可证审核。

## 4. 来源与许可证边界

本地来源记录为 Hugging Face 镜像：

- `ohlstrom/Crystallography-Open-Database-XRD-Patterns` → `COD_xrd_patterns_1000.pt`
- `ascolda/ru_en_Crystallography_and_Spectroscopy` → `crystallography_dict.json`

`data/datasets/cod/XRD_README.md` 和 `data/SOURCES.md` 对来源有记录，但没有保存上游 README、许可证正文或版本快照。COD 数据通常要求保留原始记录和引用信息，但“通常”不能代替本地许可证核验。当前状态应标为：

```text
provenance_recorded = yes (HF mirror names only)
license_verified_locally = no
ready_for_redistribution = no
ready_for_model_training = pending_license_and_axis_audit
```

## 5. 推荐用途与禁止用途

推荐用途：

1. 作为 XRD 图案匹配/表征学习的研究候选资产，先补统一的 2θ 网格、步长和归一化来源；
2. 在审计后清理 9 条全零样本，并保留原始文件不变，派生数据另存；
3. 把 `crystallography_dict.json` 只作为俄英翻译/描述语料候选，检索结果保留 `source` 与“段落翻译”说明；
4. 从 HF 镜像仓库补存 README、LICENSE、commit/revision 和抓取时间，再决定训练或再分发。

禁止用途：

1. 直接把 `.pt` 张量称为“真实 x 轴已标定的 XRD 曲线数据”；
2. 从没有 x 轴元数据的矩阵推导峰位、d-spacing、晶胞参数或物相含量；
3. 把 `crystallography_dict.json` 当作 COD 全量 CIF、结构化晶体数据库或已审核物相库；
4. 把未核验许可证的语料静默加入生产向量库、模型训练集或对外下载包；
5. 删除或覆盖原始文件来“清理”零行；应派生新文件并写审计记录。

## 6. 复现审计命令

```bash
/root/autodl-tmp/local-llama/venv/bin/python - <<'PY'
from pathlib import Path
import hashlib, json
import numpy as np
import torch

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

pt = Path('data/datasets/cod/COD_xrd_patterns_1000.pt')
obj = torch.load(pt, map_location='cpu', weights_only=True)
x = obj['patterns'].to(torch.float64).numpy()
print(pt.stat().st_size, sha256(pt), x.shape, np.isfinite(x).all())
print(x.min(), x.max(), x.mean(), x.std(), (x < 0).sum(), (x > 1).sum())

js = Path('data/datasets/cod/crystallography_dict.json')
rows = [json.loads(line) for line in js.read_text(encoding='utf-8').splitlines()]
print(js.stat().st_size, sha256(js), len(rows))
PY
```

