# 方案 C：云端做开发，本地留 Demo

> 同一套 Agent 代码，两套后端，通过环境变量切换。
> **论文、索引、知识库永不上传云端**——只有 prompt 文本经 SSH 加密隧道送到云端模型。

## 架构

```
本地 D:\Mat-AI                          云端（RTX 3080 Ti 12GB）
├─ 论文/索引/知识库  ← 永不上传 →       llama-server CUDA
├─ Agent 代码                            Qwen3-14B-Q4_K_M
├─ 4B demo (8080，离线可跑)                ↑ SSH 加密隧道
└─ 环境变量切 base_url ─────────────────┘
   本地: 不设变量 → 127.0.0.1:8080 (4B)
   开发: MAT_AI_BASE_URL=127.0.0.1:8081 → 云端 14B
```

## 为什么这样切（工程细节）

`agent/ollama.py::OllamaClient.__init__` 会读三个环境变量覆盖 config.json：
- `MAT_AI_BASE_URL` — 模型服务地址
- `MAT_AI_MODEL` — 模型名（llama.cpp 忽略，仅审计用）
- `MAT_AI_TIMEOUT` — 超时秒数

所有入口（`demo_cli.py` / `evaluate.py` / `extract_knowledge.py` / `ui/app.py`）都走
`OllamaClient`，所以**一处改动，全局生效**；不设变量时行为与原来完全一致，本地 demo 零影响。

## 云端一次性部署（在云服务器上做）

```bash
# 1. 上传整个 cloud/ 目录到云服务器（用 scp 或控制台）
scp -r cloud user@云服务器IP:~/

# 2. 一键部署（探测硬件 → 下二进制走 GitHub 加速 → 下模型走 HF-Mirror → 生成启动脚本）
bash ~/cloud/setup_cloud.sh

# 3. 启动服务（保持终端开着）
bash ~/local-llama/run-qwen3-14b.sh
```

`setup_cloud.sh` 幂等可重跑；下载中断后重跑会续传/跳过已完成部分。

## 本地每次使用

**两个窗口**：

窗口 1 — 建隧道（`cloud/tunnel.bat` 或直接执行）：
```bash
ssh -N -L 8081:127.0.0.1:8080 user@云服务器IP
```

窗口 2 — 切云端开发模式：双击 `cloud/use_cloud.bat`，然后：
```bash
python scripts/evaluate.py --limit 20     # 云端 14B 跑评测，约 1 分钟
python scripts/extract_knowledge.py       # 云端抽取论文知识
python scripts/demo_cli.py                # 云端 14B 对话
```

面试演示时：关掉隧道窗口，双击 `cloud/use_local.bat`，先启动 `start-server.bat`，
本地 4B 完整离线可跑——"全本地、数据不出本机"的卖点保留。

## 安全（必须遵守）

- 云端 llama-server 只监听 `127.0.0.1`，**绝不要**改成 `0.0.0.0` 或安全组开放 8080 公网。
- 只通过 SSH 隧道访问；云服务器安全组入站只开 22。
- 论文 PDF、索引、知识库、简历等**不要上传云端**（面试数据隐私也是加分项）。

## 成本参考

包周约 200 元（1.2 元/小时 × 168h）。建议把重活都放云端跑：
- 20 题评测：云端约 1 分钟 vs 本地 8-10 分钟
- 全量论文抽取（18 篇）：云端约 10 分钟 vs 本地 1.5 小时
- 知识索引重建、调参、对比实验都放云端

## 12GB 显存模型选择（canirun.ai 交叉验证）

| 模型 | 量化 | 权重 | 显存 | 推荐度 |
|---|---|---|---|---|
| Qwen3-8B | Q8_0 | 8.7GB | 12GB 内 | 速度快，适合快速迭代 |
| **Qwen3-14B** | **Q4_K_M** | **7.7GB** | **留 4GB 给 KV** | **默认，工具决策稳定** |
| Qwen3-32B | Q4_K_M | 16.9GB | 超 12GB | 需 CPU 卸载，不建议 |
| Qwen3-30B-A3B(MoE) | Q4_K_M | 15.9GB | 超 12GB | 需 CPU 卸载专家层 |

更换模型：改 `setup_cloud.sh` 的 `MODEL_REPO`/`MODEL_FILE`，和
`run-qwen3-14b.sh` 的 `MODEL` 路径即可；14B→8B 时把 `-ngl 99`、KV q8_0 保留不变。
