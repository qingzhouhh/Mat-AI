# CIF 物相库、上传审核与免费数据源

更新日期：2026-12-15

## 1. 结论先说

本项目做本地 XRD 物相计算**不需要先购买 API**：

- 默认使用本地已审核 CIF + `pymatgen`；
- 用户/管理员可上传 CIF，上传后先进入 `pending_review`，不会直接污染默认物相库；
- 审核通过后才合并到 XRD 默认检索；
- COD、AFLOW、OQMD、JARVIS-DFT 都可以走免费公开数据或离线导入；
- Materials Project 只作为显式可选源，必须配置 `MATERIALS_PROJECT_API_KEY` 且安装
  `mp-api`，默认不联网、不伪称免费默认源；
- ICSD 属于商业订阅库，本项目不内置、不绕过授权，也不提供抓取脚本。

所以对当前面试演示和本地部署，使用免费离线和本地审核 CIF 就足够了，不需要买
Materials Project 或 ICSD。

## 2. 当前物相库的工作方式

本地审核库目录：

```text
data/cif_library/
  library.json       # 索引、状态、来源、SHA、晶格摘要
  uploads/           # 不可变原始上传文件
  approved/          # 人工审核通过后的稳定副本
```

默认根目录可用环境变量覆盖：

```bash
export MATERIAL_AGENT_CIF_LIBRARY_ROOT=/path/to/cif_library
```

状态机：

```text
upload / offline import
-> pending_review
   -> approved
      -> 可被 predict_xrd_peaks 使用
   -> rejected
```

关键规则：

- 只接受 `.cif`，默认最大 5 MB；
- 必须是 UTF-8 文本，先用 `pymatgen` 尝试解析；
- 用 SHA-256 去重；相同 CIF 不重复存储；
- 原始文件不可变，审核只更新状态和生成 `approved` 副本；
- `pending_review` 和 `rejected` 不进入默认 XRD catalog；
- 每个条目保存 `source / source_id / source_url / license / original_filename`；
- 读取 approved 条目时再次校验路径边界和 SHA，防止本地文件被意外替换。

## 3. 上传与审核 API

### 3.1 查看物相目录和来源状态

```bash
curl -sS \
  -H 'X-User-Id: local-user' \
  http://127.0.0.1:8090/v1/cif/library | \
  /root/autodl-tmp/local-llama/venv/bin/python -m json.tool
```

返回包括：本地物相、审核状态、许可证、来源 URL，以及 `sources` 中的免费/离线/
可选源状态。`GET /v1/cif/library` 对普通用户只展示 approved 或自己上传的记录。

### 3.2 上传 CIF

```bash
curl -sS -X POST \
  -H 'X-User-Id: local-user' \
  -F 'file=@LiCoO2.cif' \
  -F 'source=COD' \
  -F 'source_id=1518739' \
  -F 'source_url=https://www.crystallography.net/cod/1518739.html' \
  -F 'license=CC0-1.0' \
  -F 'phase_name=rock-salt' \
  http://127.0.0.1:8090/v1/cif/upload | \
  /root/autodl-tmp/local-llama/venv/bin/python -m json.tool
```

上传后固定为 `status=pending_review`，此时调用 XRD 不会使用该物相。若同一文件已
存在，接口返回 `deduplicated=true`，不会产生第二份文件。

### 3.3 审核

```bash
curl -sS -X POST \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-admin' \
  -d '{"decision":"accept","reviewer":"local-admin","notes":"CIF 与来源许可已核对"}' \
  http://127.0.0.1:8090/v1/cif/PHASE_ID/review | \
  /root/autodl-tmp/local-llama/venv/bin/python -m json.tool
```

只有 `admin` 或 `local` 身份可以审核。审核记录同时写入统一 `reviews` 复核队列
（`scope=cif_phase`），因此可以通过：

```text
GET  /v1/reviews?status=pending
POST /v1/reviews/{review_id}/decision
```

查询和决策。通用 review decision 会同步 CIF 状态，避免出现“审核队列已通过但
XRD 仍不可用”的分裂状态。

## 4. 离线批量导入

脚本位置：

```text
scripts/import_cif_library.py
```

最小用法：

```bash
export PY=/root/autodl-tmp/local-llama/venv/bin/python

$PY scripts/import_cif_library.py data/offline_cif \
  --source COD \
  --license '原记录许可证' \
  --recursive \
  --output outputs/cif_import.json
```

设计约束：

- `--source` 和 `--license` 必须显式提供，禁止把来源不明文件伪装成 COD；
- 导入后全部是 `pending_review`，脚本不会自动 approve；
- 输出 `found / imported_pending_review / deduplicated / failed`；
- 建议按数据集分目录，例如 `data/offline_cif/cod/`、`aflow/`、`oqmd/`，方便
  保留各自 LICENSE 和引用说明。

## 5. 免费与可选物相数据源

| 来源 | 是否免费 | 推荐接入方式 | 备注 |
| --- | --- | --- | --- |
| 本地人工审核 CIF | 是 | 默认 | 最可控，推荐面试/内网演示主路径 |
| COD（Crystallography Open Database） | 是 | 离线下载后导入 | 实验 CIF 丰富；逐条记录并保留每条记录的许可证/引用 |
| AFLOW | 是 | 公开 REST 或离线数据 | 保留 AFLOW source ID、计算方法和引用；公开接口无需项目购买 key |
| OQMD | 是 | 离线数据集下载 | 多为 DFT 计算结构，不等于实验 CIF，必须标注来源类型 |
| JARVIS-DFT | 是 | 离线数据集下载 | DFT 结构/性质数据，保留 dataset 版本和 DOI |
| Materials Project | 可选 | 显式 API key + `mp-api` | 默认关闭；只有用户明确选择并配置 key 才联网，未配置直接报错，不静默回退 |
| ICSD | 否（订阅商业库） | 不内置 | 必须由用户自行取得授权；本项目不绕过许可 |

### 5.1 Materials Project 当前状态

状态接口通过 `GET /v1/xrd/phases` 中的 `materials_project` 字段暴露：

```json
{
  "configured": false,
  "client_installed": false,
  "available": false,
  "default_source": false,
  "network_used_by_default": false,
  "optional": true,
  "api_key_required": true,
  "free_default": false
}
```

即使未来配置了 `MATERIALS_PROJECT_API_KEY`，也只有请求显式指定
`source=materials_project` + `material_id` 时才会发起网络请求；默认本地路径不会
因为配置了 key 而改变。

## 6. XRD 物相计算的使用边界

`predict_xrd_peaks` 的推荐输入：

```json
{
  "source": "local",
  "formula": "LiCoO2",
  "phase": "layered",
  "max_two_theta": 80
}
```

规则：

- 本地 catalog 中的物相必须关联真实 CIF 文件；缺文件时返回明确错误；
- 同一化学式有多种晶型时必须显式传 `phase`，不能自动猜一种；
- 结果说明计算波长（默认 Cu Kα）、晶体来源和使用条件；
- 这是**由结构计算的 powder XRD 峰位/相对强度**，不等同于实验精修，
  也不自动给出实验峰宽、背景或仪器展宽；
- 审核通过的 CIF 会自动出现在 catalog，未审核上传不会出现在 XRD 结果里。

## 7. 面试表达

可以这样说明：

> 我们没有把 XRD 绑定到某个付费 API。默认链路是“本地审核 CIF + pymatgen”，
> 上传文件先做格式/晶格/SHA/许可证检查，人工通过后才进入默认物相库。COD、
> AFLOW、OQMD、JARVIS 都可以免费离线或公开接口接入；Materials Project 只作为
> 可选适配器，没有 key 就直接报 `materials_project_not_configured`，不会偷偷联网。
> ICSD 是商业库，我们不内置也不绕授权。这样系统在无外网、无 API 预算下也能跑，
> 同时保留未来接付费源的边界。
