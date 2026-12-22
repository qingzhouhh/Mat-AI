# GPU 显存完整性与新节点验收记录（2026-12-22）

本文记录当前生产主机 RTX 3090 的显存完整性故障、三步复现实验，以及迁移到新 GPU
节点后必须执行的分层验收。这里的测试只做 GPU 显存写入与回读，不修改业务数据；
测试进程退出后自动释放临时显存。

可直接复制执行的完整命令（含停止旧进程、启动 `llama-server`、启动 Agent `dual`、
VLM 上传与工具验收、失败回滚）见
[GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md)。

## 1. 当前结论

- GPU：NVIDIA GeForce RTX 3090，24 GB 级显存；驱动 `595.71.05`，CUDA `13.2`。
- 故障现象：GPU 显存分配成功，但从 CPU 写入 GPU 后再读回，部分字节发生变化。
- 故障位置：冷重启后空载探针 5/5 通过；加载模型并占用约 `12832 MiB` 后立即复现；
  单进程分配 16 GiB 时，在约 `11.68 GiB` 偏移处再次出现读回错误。
- 已排除：显存不足、OOM、高温、多进程并发互相覆盖。
- 尚不能仅凭脚本区分：具体是显存颗粒、显存控制器、供电/主板还是驱动栈。
- 运行结论：当前节点不能再运行 `llama-server`、Qwen3-Embedding、Qwen-VL 或
  MatCurvs 的 GPU 分支；必须先迁移到健康 GPU 节点或更换 GPU。

这不是单纯的“GPU 变慢”，而是显存数据完整性故障。损坏可能影响模型权重、KV Cache、
attention mask、索引和中间张量，最危险的表现是 CUDA 不报错但最终结果算错。

## 2. 降低显存使用是否能规避

可能暂时避开高段故障区域，但不能作为正式修复。

- 空载 256 MiB 探针能通过，说明低占用时不一定命中故障区域。
- CUDA/PyTorch 分配器不保证模型始终落在固定物理地址，KV Cache 增长、碎片或其他
  GPU 服务加入都可能使后续缓冲区进入坏区域。
- `llama-server` 单独约占 `9.3 GiB`，加上文献 Embedding、MatCurvs GPU 分支和
  Qwen-VL 后会继续增长。
- 即使缩小上下文、减少 KV Cache 或部分 offload 到 CPU，也不能证明未命中坏单元。

因此：降低显存只能在明确标注“临时、降级、未通过硬件验收”的情况下用于排查；不能
用于正式回答、定量计算或对外演示，也不能据此宣称 GPU 已恢复。

## 3. 三步复现实验

执行目录：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
PY=/root/autodl-tmp/local-llama/venv/bin/python
```

### 3.1 第一步：空卡状态 256 MiB 回环 5 次

先确认 GPU 上没有 Agent、`llama-server` 或其他计算进程，然后执行：

```bash
for i in $(seq 1 5); do
  echo "=== GPU probe $i/5 ==="
  "$PY" scripts/check_gpu_memory_integrity.py --json \
    --report data/runtime/gpu_integrity.json || exit 1
done
```

脚本逻辑见 `matcurvs_patch/vision_compat.py::probe_gpu_memory_integrity`：分配 256 MiB
GPU 缓冲，用 CPU 源数据分别写入 `0x00` 和 `0xFF`，H2D 复制、CUDA synchronize、
D2H 复制回 CPU，再做逐字节比较。

冷重启后的实际结果：`1/5` 到 `5/5` 均通过：

```json
{
  "ok": true,
  "status": "passed",
  "size_mib": 256,
  "patterns_checked": [0, 255]
}
```

该结果只说明空载时分配到的显存区域暂时正常，不能作为整卡健康证明。

### 3.2 第二步：加载完整 GPU 服务后再次检查

启动 `llama-server` 与 Agent `dual` 栈；实际运行态为 7 个 MCP、4 个 Worker、OCR、
Plottracer 和 `llama-server` 均 ready。检查显存：

```bash
nvidia-smi \
  --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu,driver_version \
  --format=csv,noheader
nvidia-smi \
  --query-compute-apps=pid,used_memory,process_name \
  --format=csv,noheader
```

实际输出：

```text
29, 12832 MiB, 11295 MiB, 0 %, 595.71.05
7606, 9298 MiB, /root/for_SICCAS/local-llama/src/build/bin/llama-server
10557, 3034 MiB, /root/autodl-tmp/local-llama/venv/bin/python
11099, 480 MiB, /root/autodl-tmp/local-llama/venv/bin/python
```

随后运行与第一步相同的探针：

```bash
"$PY" scripts/check_gpu_memory_integrity.py --json
```

第一次即失败：

```json
{
  "ok": false,
  "status": "failed",
  "size_mib": 256,
  "pattern": 0,
  "mismatch_count": 171,
  "first_offset": 644380,
  "expected": 0,
  "observed": 85,
  "message": "gpu_memory_integrity_failed: 171 byte mismatches in 256 MiB pattern=0x00 probe; first offset=644380, expected=0x00, observed=0x55. GPU VRAM is unreliable; do not run model inference on this GPU until it is reset or replaced. Deterministic CV fallback is safe."
}
```

判读：

- 256 MiB 分配成功，没有 OOM，因此不是显存容量不足。
- GPU 温度为 29°C、利用率为 0%，当前不是过热或高负载导致。
- `0x00` 写入后有 171 个字节回读为 `0x55`，即发生位翻转/卡位。
- `first_offset=644380` 是这 256 MiB 测试缓冲内部的偏移，不是整卡全局地址。

### 3.3 第三步：单进程 16 GiB 隔离测试

停止 Agent 和 `llama-server`，确认 GPU 上没有计算进程后执行。这个测试在单个 Python
进程内先连续占住 16 GiB，再对全部缓冲区写入并回读，用于排除多个 CUDA 进程互相干扰：

```bash
"$PY" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("cuda unavailable")
    sys.exit(2)

torch.cuda.init()
free_b, total_b = torch.cuda.mem_get_info()
print(
    f"gpu={torch.cuda.get_device_name(0)} "
    f"total_gib={total_b / 2**30:.2f} "
    f"free_gib={free_b / 2**30:.2f}"
)

chunk_mib = 256
chunks = 64  # 64 × 256 MiB = 16 GiB
chunk_bytes = chunk_mib * 1024 * 1024
src = torch.empty(chunk_bytes, dtype=torch.uint8, device="cpu")
dst = torch.empty(chunk_bytes, dtype=torch.uint8, device="cpu")
gpu_chunks = []

try:
    for _ in range(chunks):
        gpu_chunks.append(
            torch.empty(chunk_bytes, dtype=torch.uint8, device="cuda:0")
        )
    torch.cuda.synchronize()
    print(f"allocated_gib={len(gpu_chunks) * chunk_mib / 1024:.2f}")

    for round_idx in range(1, 4):
        for pattern in (0x00, 0xFF):
            src.fill_(pattern)
            for chunk in gpu_chunks:
                chunk.copy_(src, non_blocking=False)
            torch.cuda.synchronize()

            for idx, chunk in enumerate(gpu_chunks):
                dst.copy_(chunk)
                if not torch.equal(dst, src):
                    mismatch = dst != src
                    bad_count = int(mismatch.sum().item())
                    first = int(mismatch.nonzero()[0].item())
                    print(
                        "FAILED "
                        f"round={round_idx} "
                        f"pattern=0x{pattern:02x} "
                        f"block={idx} "
                        f"block_offset={first} "
                        f"global_offset={idx * chunk_bytes + first} "
                        f"mismatch_count={bad_count} "
                        f"expected=0x{int(src[first].item()):02x} "
                        f"observed=0x{int(dst[first].item()):02x}"
                    )
                    sys.exit(1)
            print(f"round={round_idx} pattern=0x{pattern:02x} passed")

    print("ALL_PASSED")
finally:
    gpu_chunks.clear()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
PY
```

实际输出：

```text
gpu=NVIDIA GeForce RTX 3090 total_gib=23.56 free_gib=23.30
allocated_gib=16.00
FAILED round=1 pattern=0x00 block=46 block_offset=193335324 global_offset=12541366300 mismatch_count=1 expected=0x00 observed=0x04
```

换算与含义：

- 单进程成功分配 16.00 GiB。
- 第二轮及后续轮次不再需要执行，因为第一轮已失败。
- 第 46 个 256 MiB 块内、块偏移 `193335324` 处，一个字节从 `0x00` 变成 `0x04`。
- 全局偏移 `12,541,366,300` 字节，约 `11.68 GiB`。
- 只有一个 CUDA 进程，因此不是 `llama-server` 与 MCP 多进程互相覆盖显存导致的。

## 4. 证据能确定什么、不能确定什么

已经确定：

1. GPU 在写入后回读时出现可复现的数据不一致。
2. 不是显存容量不足、OOM、温度过高或多进程内存竞争。
3. 冷重启不能修复；占用到高段显存后仍会复现。

目前不能仅凭脚本确定：

1. 具体坏的是哪一颗 VRAM 颗粒或哪一个存储单元。
2. 是否由显存控制器、供电、PCIe/主板信号或云主机底层导致。
3. 是否能完全排除驱动/CUDA 栈；换到健康节点后若稳定通过，可反证原节点问题。

向云平台提交时可使用：

> RTX 3090 24GB，驱动 595.71.05，CUDA 13.2。冷重启后空载 256 MiB H2D/D2H
> 字节回环 5/5 通过；加载模型占用 12832 MiB 后立即出现 171 字节 `0x00→0x55`。
> 停止全部 GPU 服务后，单进程分配 16 GiB 的回环测试在全局偏移
> 12,541,366,300 字节（约 11.68 GiB）处出现 `0x00→0x04`。重启后可在高段显存
> 占用时复现，疑似 VRAM/显存控制器或节点硬件故障，请更换 GPU 节点。

## 5. 新 GPU 节点验收门槛

任何一项失败都停止后续步骤并更换节点，不要带病启动模型。

### 门禁 A：空载大显存与基础探针

1. 确认 GPU 无计算进程。
2. 执行 `scripts/check_gpu_full_vram.py --total-gib 16 --chunk-mib 256 --rounds 3 --json --report data/runtime/gpu_integrity.json`，
   要求 3 轮全部通过。
3. 执行 256 MiB 探针 5 次，要求全部 `ok=true`、退出码 0。

### 门禁 B：加载文本模型

`llama-server` 的后台启动、日志、PID、就绪等待和失败停止命令见
[GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md) 第 3 节。

1. 启动 `llama-server`，等待 `http://127.0.0.1:8080/health` 返回 ok。
2. 记录 `nvidia-smi` 显存和进程信息。
3. 再执行 256 MiB 探针 5 次，要求全部通过。

### 门禁 C：加载完整 Agent GPU 服务

Agent `dual` 的精确启动与环境检查命令见
[GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md) 第 4 节。

1. 执行 `scripts/local_stack.sh start dual`。
2. 执行 `scripts/local_stack.sh status` 和 `scripts/local_stack.sh check-http`。
3. 在 7 个 MCP、OCR、Plottracer、`llama-server` 全部运行后，执行 256 MiB 探针 5 次。

### 门禁 D：完整 Qwen-VL 路径

1. 运行一次真实图片分类或曲线计数，确认 Qwen-VL 能加载并完成推理。
2. 视觉模型加载完成后，再执行 256 MiB 探针 3～5 次。
3. 全部通过后，才可重新执行 `scripts/share_studio.sh share` 生成新的外部演示链接。

## 6. 当前主机操作状态

- 当前节点未通过验收：Agent 栈、`llama-server` 和 Tunnelmole 应保持停止状态。
- `local_stack.sh stop` 停止 Agent 与隧道，但不会停止单独启动的 `llama-server`；必须按
  `data/runtime/llama-server.pid` 校验命令行后再发送 `SIGTERM`。
- 任何旧公网链接在隧道停止或主机重启后不可再当作有效入口；新节点验收通过后再生成。
- 不要把一次空载探针通过写成 GPU 健康，也不要在故障节点上报告正式 VLM 准确率。

