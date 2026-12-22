# Agent Deployment Status

Updated: 2026-12-21

## Running local stack

Start, inspect and restart the local deployment with:

```bash
./scripts/local_stack.sh start
./scripts/local_stack.sh status
./scripts/local_stack.sh restart local
./scripts/local_stack.sh restart api
./scripts/local_stack.sh restart dual
./scripts/local_stack.sh stop
./scripts/local_stack.sh check-stdio
./scripts/local_stack.sh check-http
```

`local` 模式用于本机无认证体验；`api` 模式从 `data/runtime/security.env`
加载 token，强制业务 HTTP API 和 7 个 Streamable HTTP MCP 鉴权；`dual` 模式
同时运行 8090（本机免 Key）和 8091（强制 API Key）。三种模式共用同一 SQLite
任务库、四个 Worker 和 MCP 工具，stdio MCP 均保持可用。

当前栈保留在 `dual` 模式：

```text
127.0.0.1:8090   本机 local 入口，无 Key；不得映射公网
127.0.0.1:8091   公共鉴权入口；外网隧道/反代只映射此端口
```

实测鉴权矩阵：

```text
8090 /v1/operations 无 Key -> 200
8091 /v1/operations 无 Key -> 401
8091 /v1/operations 带 Key -> 200
local/public /ready -> true / true
```

`dual` 模式中 MCP 8103–8109 仍只监听 loopback。若外部 MCP client 需要直连，
应使用独立受控 `api` 部署。

Managed processes:

| Service | Address | Status |
| --- | --- | --- |
| Agent local API | `http://127.0.0.1:8090` | running |
| Agent authenticated API | `http://127.0.0.1:8091` | running |
| CPU worker | durable SQLite queue | running |
| Model worker | durable SQLite queue | running |
| Vision worker | durable SQLite queue | running |
| GPU worker | durable SQLite queue | running |
| materials-calc MCP | `http://127.0.0.1:8103/mcp` | running |
| document MCP | `http://127.0.0.1:8104/mcp` | running |
| matcurvs MCP | `http://127.0.0.1:8105/mcp` | running |
| literature MCP | `http://127.0.0.1:8106/mcp` | running |
| property MCP | `http://127.0.0.1:8107/mcp` | running |
| structure MCP | `http://127.0.0.1:8108/mcp` | running |
| ELN MCP | `http://127.0.0.1:8109/mcp` | running |
| PaddleOCR shared service | `data/runtime/ocr-paddle.sock` | running |
| Plottracer shared service | `data/runtime/plottracer.sock` | running |
| llama-server | `http://127.0.0.1:8080` | running separately |

`GET /mcp` returns HTTP 400 because Streamable HTTP expects MCP protocol
requests. The port being reachable and an MCP client completing initialization
are the readiness criteria.

MCP protocol smoke test completed for all seven endpoints. Tool counts:

```text
materials-calc 13
document        10
matcurvs        6
literature      2
property        3
structure       3
eln             4
```

当前总计 41 个工具。Materials Project 是 `materials-property:8107` 内部的数据
Provider，不再占用独立端口；该服务对外提供 `predict_property`、
`discover_materials` 和 `compare_materials`。
`materials-literature` 和 `matcurvs` 是共享常驻模型服务；
本地栈使用 `MATERIAL_AGENT_TOOL_TRANSPORT=auto`，但默认将这两个 server 列入
`MATERIAL_AGENT_SHARED_ONLY_SERVERS`，避免 worker 重复加载 embedding、reranker
或 VLM。2026-12-19 完成 Materials Project 路由加固和本地知识补充后全量回归为
`537 passed, 21 subtests passed`。

2026-12-20 撤回实验性项目上下文和空位/缺陷入口后，当前注册表为
7 MCP servers / 41 tools。完成 GPU 显存完整性预检、Qwen-VL placeholder 安全
兼容和加载前阻断后，2026-12-20 `agent/tests` 全量回归为
`542 passed, 4 warnings, 0 failed`。2026-12-21 新增 `dual` 模式启动器、
API Key 初始化、遮挡/相切/自动 K/图例全局绑定及常驻隧道测试后，当前全量结果为
`727 passed, 5 warnings, 21 subtests passed`（历史快照；2026-12-22 已更新为
仓库全量 `755 passed`、`agent/tests` `624 passed`）。同一版本新增了外网分享守护和
Studio/Chat 无感鉴权引导脚本。

双入口实现：

- `scripts/local_stack.sh restart dual` 同时启动 `agent-api`（8090）与
  `agent-api-public`（8091）；
- `scripts/run_public_api.py` 负责 8091 鉴权进程，从 runtime env 读取密钥且不在
  命令行暴露值；
- `scripts/init_api_key.py` 生成随机 Key、保留已有外部 provider 凭据并保持
  `security.env` 为 `0600`；
- `local` 与 `api` 模式保持原有行为，`restart local` / `restart api` 均通过回归。

### 外网分享与一键无感鉴权

临时向外部演示时使用 `scripts/share_studio.sh`，无需把 API Key 填进页面：

```bash
scripts/share_studio.sh share
scripts/share_studio.sh share --base-only
scripts/share_studio.sh status
scripts/share_studio.sh url
scripts/share_studio.sh resume
scripts/share_studio.sh stop
```

脚本按 `data/runtime/stack.mode` 选择转发目标：`dual` 转发 `8091` 并附带
`#access_token=...` 的完整链接，`api` 转发带鉴权的 `8090` 并附带完整链接，
`local` 只转发本机免鉴权的 `8090` 基础链接。推荐外部演示使用 `dual`。

`one_click_studio_url` 中的令牌位于 URL fragment，浏览器不会把它发送到 HTTP
服务器。Studio 和 Chat 在加载业务脚本前运行
`web/assets/mat-ai-access-bootstrap.js`，自动把令牌写入
`materialsAgentStudioApiKey`、`materialsChatApiKey` 两个 `localStorage` 键，并
立即用 `history.replaceState` 清除地址栏 fragment。因此接收方打开链接即可使用，
不需要手工输入 API Key。

必须注意：

- `8091` 仍执行服务端鉴权；无令牌访问 `/v1/operations` 仍返回 `401`；
- one-click 链接等同于持有有效凭据，只应私下发给可信演示对象；
- 隧道由独立常驻守护 `scripts/tunnelmole_daemon.py` 管理；`local_stack.sh
  restart dual/local/api` 不会停止隧道，因此应用更新不会主动改变当前地址；
- 免费 Tunnelmole 只提供随机地址；守护/客户端重连、主机重启或底层会话重建后仍
  可能变化。真正固定地址需要 Tunnelmole 付费预订子域，或 Cloudflare Named
  Tunnel / 固定公网主机反向代理；
- 已购买 Tunnelmole 预订子域并按其控制台完成客户端一次性配置后，可设置
  `MATERIAL_AGENT_TMOLE_SUBDOMAIN=mat-ai-demo` 再执行 `share`，脚本会调用
  `tmole <port> as mat-ai-demo.tunnelmole.net`；不要把 API Key 写进仓库或脚本；
- 需要让旧链接立即失效时，重新生成运行密钥并重启 `dual`：

```bash
$PY scripts/init_api_key.py --force
scripts/local_stack.sh restart dual
scripts/share_studio.sh share
```

公网入口验证应保持：`/studio` 返回 `200`，`/assets/mat-ai-access-bootstrap.js`
返回 `200 application/javascript`，无令牌 `/v1/operations` 返回 `401`，带令牌返回
`200`。外网隧道和反向代理不得转发免认证的 `8090`。

### 当前主机的 GPU 安全状态

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_gpu_memory_integrity.py --json
```

2026-12-22 冷重启后的复测顺序如下：

```text
空载 256 MiB 探针: 5/5 passed
加载 llama-server + GPU MCP 后（12832 MiB 已用）: 首次即 failed
完整加载后 mismatch: 171 bytes, 0x00 -> 0x55, first_offset=644380
停止 GPU 服务后、单进程 16 GiB 隔离测试: 第 1 轮 failed
单进程失败位置: block=46, global_offset=12541366300 (about 11.68 GiB), 0x00 -> 0x04
```

这证明冷重启不能修复高段显存的数据完整性故障，并排除了显存不足、高温以及
`llama-server`/MCP 多进程互相覆盖。`matcurvs` 在任何 VLM 加载前执行完整性门禁；
失败时以 `gpu_memory_integrity_failed` 快速转入确定性/CV 降级。当前主机已停止
Agent、`llama-server` 和隧道，等待迁移；不宣称 Qwen-VL 推理成功，也不能用当前
节点给出正式文本或视觉准确率。完整复现记录见
[GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

服务本身保持 `ready=true`：确定性 `extract_curves`、文档/结构/属性/文献/ELN
工具不受 VLM 阻断影响。最新定向重型 smoke 中 4 个 VLM 工具按设计安全返回
`degraded`，`extract_curves=ok`。

Repeat this protocol-level check with:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_mcp_stack.py
```

## Durable operations

Current worker operations:

```text
artifact.register
debug.echo
document.batch.ingest
document.batch.manifest
document.extract
literature.search
matcurvs.extract
matcurvs.extract.precision
model.centerline.train
model.centerline.evaluate
model.instance.review_queue.build
model.instance.auxiliary.train
model.candidate.router.train
model.finetune
model.instance.dataset.build
model.instance.embedding.train
model.instance.evaluate
model.union.dataset.build
pdf.chart.workflow
pdf.document.figures
pseudo.mn.mine
quality.attribute
retrieval.index.build
retrieval.semantic.build
```

`GET /v1/operations` exposes the visible operation list, resource class,
timeout and retry policy for API clients.

Centerline operations:

```text
model.centerline.train
  -> full-resolution FPN centerline decoder
  -> L1 + approved synthetic + quality-gated Mn A_union

model.centerline.evaluate
  -> centerline-first trajectory recovery
  -> LR0.5 / LR0.6 / LR0.7 on an explicit instance manifest
```

Both are restricted to operator roles by the API. Training refuses L2 as a
source and records `l2_training=false` in the result.

Instance correction and routing operations:

```text
model.instance.review_queue.build
  -> ranked overlap/crossing correction tasks and previews

model.instance.auxiliary.train
  -> overlap-ignore query instances + union/centerline auxiliary stages

model.candidate.router.train
  -> label-free candidate feature routing with promotion gate
```

Input files are resolved inside `data/uploads/<user_id>/`. Generated files are
written under `data/outputs/<user_id>/<task_id>/<job_id>/`. Worker completion
automatically registers supported output files in the content-addressed
artifact store and returns `artifact_ids` with the job result.

Verified smoke jobs:

- `document.extract`: queued -> claimed -> succeeded; text and JSON outputs
  registered as artifacts.
- `matcurvs.extract`: queued -> claimed -> succeeded on a real L1 chart;
  detected-plot-area normalized fallback used; exact requested K returned.
- MatCurvs rescue runtime now attempts Plottracer automatic axes, then official
  Axis YOLO normalized extraction, then local plot-area/remove-grid. An
  adapter-level missing-axis smoke returned four curves with
  `coordinate_space=normalized_manual`; the MCP HTTP chain also exercised
  automatic axes and its final local fallback without inventing curves.
- Raster Plottracer points now receive the validation-selected `(-1,-1)`
  bottom-left-to-index correction. The live MCP response records
  `pixel_center_correction=[-1.0,-1.0]`.
- 截至 2026-12-18 最新 v73（通用早退结构门禁 + marker/列密度边界修复）
  对 90-panel Hold-90 的串行冷测合并结果为：90/90 有效、0 errors、exact K
  **100%**；mean matched IoU = **0.556042**，panel LR0.5 / LR0.6 / LR0.7 =
  **69.07% / 50.93% / 24.43%**，curve-weighted = **70.94% / 54.68% / 29.56%**。
  相对 v70 的 0.550389 / 68.52% / 49.30% / 23.87% / 69.95% / 53.20% / 29.06%，
  IoU +0.005653、LR0.6 +1.48 个百分点。报告：
  `eval/agent_hybrid_hold90_20261217/v73_hold90_structural_gate_merged.json`。
- 历史部署链路曾报告 panel LR0.5 **48.17%** / curve-weighted **53.69%**；该数字
  只代表旧版本，不能作为当前 v70 的指标。
- 通过真实 HTTP 批量链路（上传 -> `/v1/chat/batch` -> worker -> artifact）重跑
  Test100：100/100 完成，`ok=68`、`degraded=32`，曲线数匹配 **100/100**，
  图型匹配 95/100，problem samples 6 个，坐标 real_x 就绪 98/100，验证通过
  100/100；总耗时 422.968 s，平均 4.23 s/图（4 个并发批任务、0 轨迹缓存命中）。
  Test100 没有逐曲线像素 GT，因此这里不报告 LR/IoU。
- Automatic K on the same hold has 85.56% exact count with
  Qwen2.5/Qwen3 conservative consensus. Actual extraction under predicted K
  reaches panel-mean LR0.5 **47.89%**.
- Single-panel vector PDFs now bypass PNG rendering and go directly through
  Plottracer. Calibration confidence, adaptive grid removal and fitted peak
  analysis are exposed in MCP results.
- `count_chart_curves_cv` exposes an independent legend/long-span/color K
  signal. It is used for count audit, disagreement support and explicit
  fallback when both VLMs fail.
- PDF chart workflows expose `count_policy=interactive|lr|exact|analysis`;
  `lr` avoids under-counting while `exact` preserves conservative clean-export K.
- Physical coordinates now pass a strict calibration gate and are exported
  separately from pixel/normalized coordinates.
- PaddleOCR runs after aligning PaddlePaddle 3.2.1 with PaddleOCR 3.8.0;
  `PP-OCRv5_server` and a robust monotonic tick filter are now the configured
  Paddle axis-calibration path. Validation20 x coverage is 20/20 versus
  RapidOCR's 16/20; RapidOCR remains the fallback backend.
- Plottracer fallback trajectories are post-calibrated through Axis YOLO and
  the Paddle/Rapid OCR selector. Live HTTP MCP regression on `6808626c..._2`
  now returns `real` coordinates instead of `normalized_manual`.
- Raster Plottracer calls now consume Legend YOLO boxes through the upstream
  `--mask` option. On seven validation panels with detected legends, LR0.5
  improved from 34.52% to 48.81% with zero measured regressions. The local
  foreground fallback was tested separately and remains unmasked because it
  showed no gain.
- Deterministic QA now supports `y_at_x`, range argmax, FWHM, Raman peak and
  I-D/I-G, stacked offset, amplitude and EIS intercept tasks. The rigorous
  manual run executed 187/188 questions at 76.06% tolerance accuracy.
- L2 QA prediction migration now calibrates gated pseudo trajectories through
  Axis YOLO plus Paddle/RapidOCR and performs range-based Hungarian identity
  matching against L2 metadata. In a 20-panel A-grade pilot, 7 panels reached
  full real x/y, 11 reached x-real only and 2 failed calibration. The seven
  full-real panels produced 17 executable and 11 passing scaled QA questions.
- PDF chart workflows accept `analysis_args`, allowing `x_query`,
  `curve_label`, ranges and calculation parameters to flow from retrieval to
  curve extraction and deterministic analysis.
- A real Figure 8 PDF smoke completed page retrieval, caption selection, three
  panel extractions and `y_at_x`. One cycle-axis panel returned 2.6275 V; two
  capacity-axis panels correctly rejected the cycle query as out of range.
- Failure attribution now emits repair routes: joint multi-track, embedding
  re-separation, curve identity review and gap/spike repair.
- Mutual-exclusion DP was implemented and benchmarked. It improved sequential
  DP from 21.00% to 22.00% LR0.5 on validation20, but remained below the
  faster hybrid at 26.00%; it is benchmark-only.
- Ten new leakage-safe Mn PDFs were mined for source-shape expansion. They
  produced 27 routed panels, 10 A_union / 37 curves, 14 B and 3 C. The
  A_union trajectories were converted into a union-only training dataset.
  A second complete batch added 38 routed panels / 89 A_union curves across
  twenty processed PDFs; two papers had no routed line panels. The third
  completed batch added 20 A_union panels / 59 curves, and a multi-figure
  batch added 19 A_union panels / 107 curves. Training-eligible unique source shapes are now 733, up from the original
  203-shape synthetic basis.
- Foreground/LineFormer consensus over 27 L2 pilot panels produced 8
  A-consensus panels / 14 curves. On real Mn data, batch1 produced 0/10
  A-consensus and batch2 produced 6/20 (11 curves), so teacher agreement is
  not yet stable enough for bulk relabeling. The first 8 A panels of batch3
  again produced zero consensus curves.
- A Qwen3-VL-4B correction-proposal pilot processed five high-overlap tasks
  with zero JSON parse errors and zero unsupported edit operations. The
  deterministic correction validator accepted these no-change proposals.
- SAM2.1 Hiera-Tiny is installed and loadable. Its first prompted refinement
  preserved only 0.4258 IoU with the original mask and captured 0.5802 of
  other curve pixels, so the validator correctly rejected it as a union-like
  cross-curve mask.
- The Materials-calc, Document and MatCurvs HTTP MCP servers were restarted.
  All seven endpoints pass protocol initialization after the QA changes.
- MinerU 4.4.5 is installed under `/root/autodl-tmp/mineru-venv` with local
  basic-tier models under `/root/.mineru`. It is exposed as optional
  `extract_pdf_document_mineru`; PyMuPDF remains the default because MinerU
  Markdown lacks picture bounding boxes and is slower on chart PDFs.
- L2 foreground pseudo-label mining supports leakage-safe paper manifests and
  the current foreground model. The 200-panel pilot produced 128 A / 69 B /
  3 C; L2 remains auxiliary research data, not a production training source.
  higher on validation20.
- `model.finetune`: runs a constrained warm-start foreground fine-tune through
  the GPU worker; training progress is checkpointed to `progress.json` and
  best/last/metrics outputs are registered as artifacts.
- `model.instance.dataset.build`: converts manual L1 polylines into persistent
  per-curve masks/centerlines and paper-disjoint manifests.
- `model.instance.embedding.train`: trains manifest-backed centerline and
  pixel-embedding branches, reporting centerline F1 and cluster purity before
  any final LR claim.
- `model.instance.evaluate`: runs stable `model.eval()` evaluation for a
  checkpoint and manifest, and records the metrics artifact.
- `model.union.dataset.build`: converts gated A_union pseudo trajectories into
  union-only weak-supervision masks with unique panel paths.

Latest instance dataset job:

```text
job_15b623549144494eb220
train: 94 panels / 207 curves / 68 papers
val:   20 panels / 45 curves / 17 papers
hold:  89 panels / 201 curves / 71 papers
paper overlap across splits: zero
```

## Access for another user

The current deployment is loopback-only. For a controlled demo, use an SSH
tunnel rather than exposing ports publicly:

```bash
ssh -N \
  -L 8090:127.0.0.1:8090 \
  -L 8103:127.0.0.1:8103 \
  -L 8104:127.0.0.1:8104 \
  -L 8105:127.0.0.1:8105 \
  -L 8106:127.0.0.1:8106 \
  -L 8107:127.0.0.1:8107 \
  -L 8108:127.0.0.1:8108 \
  -L 8109:127.0.0.1:8109 \
  user@materials-host
```

The remote user then accesses `http://127.0.0.1:8090/studio` (or `/chat`) and the
Streamable HTTP MCP endpoints through the tunnel. Use `local` mode for a trusted
local-only tunnel, or `api` mode with a per-user token for a shared demo. stdio
requires no port and is unchanged. For ordinary application users, REST is
preferred; MCP is for Codex, Claude Code and other MCP-capable clients.

No public HTTPS reverse proxy is installed on this host. The Streamable HTTP
endpoints are plain HTTP on loopback; do not expose them directly to the public
internet. A public deployment still requires TLS termination at a reverse proxy,
API-key/OIDC identity, quotas, request-size limits and audit logging.

Direct public exposure still requires:

- authenticated reverse proxy;
- API key or OIDC identity;
- tool allowlists and per-user quotas;
- request-size and timeout limits;
- TLS and audit logging.

## Not yet complete

- PostgreSQL migration for jobs, metadata and audit;
- Redis/RQ/Temporal distributed queue;
- MinIO/S3 artifact backend;
- Docker image build on this host (Docker is not installed);
- public reverse proxy plus OIDC/RBAC and distributed quotas;
- backup, retention and disaster recovery;
- a dedicated high-concurrency Qwen-VL service.

Runtime hardening added:

- heartbeat, cancellation and attempt counters on every job;
- killable handler-child processes with operation timeouts;
- structured retryable/non-retryable error classes;
- API bearer/API-key identity, user isolation and quotas;
- MCP authentication middleware and request/session limits;
- Docling-to-PyMuPDF fallback;
- operator path allowlists for legacy batch handlers.

Verified on the live local stack:

- handler child success with automatic artifact registration;
- running job cancellation reached `cancelled` in under one second;
- transient job retried once and succeeded on attempt 2;
- timeout job failed with `error_code=timeout`;
- `/metrics` reports stale running jobs and error classes;
- all seven MCP endpoints still pass protocol initialization.
- only `mcp-matcurvs` was restarted after the Legend-mask change; the other six
  MCP servers and both workers stayed online. Port 8105 returned HTTP 400 for
  an intentionally incomplete `GET /mcp`, which confirms the listener is up.
  The Codex stdio MatCurvs process remains old until Codex itself is restarted.

The Compose skeleton and application boundaries remain in
`deploy/docker-compose.yml`; it is not claimed as a built container deployment.
