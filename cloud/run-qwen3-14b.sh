#!/usr/bin/env bash
# ============================================================================
# 优化版 llama-server 启动器 · Qwen3-14B Q4_K_M · 12GB 显存
# 按专家范式实现：参数探测 / 硬件探测 / 端口探测 / 精确采样 / KV量化 /
#                 flash-attn / 中文日志翻译 / 彩色参数摘要
# 用法：bash run-qwen3-14b.sh        关闭：Ctrl+C
# ============================================================================
set -uo pipefail   # 注意：不用 -e，llama-server 的 stderr 日志不能触发退出

INSTALL_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${INSTALL_DIR}/bin/llama-server"
MODEL="${INSTALL_DIR}/models/Qwen3-14B-Q4_K_M.gguf"
PORT=8080

# ---------- 彩色输出 ----------
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info() { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }

if [ ! -x "$BIN" ]; then echo -e "${RED}找不到 llama-server: $BIN${NC}"; exit 1; fi
if [ ! -s "$MODEL" ]; then echo -e "${RED}找不到模型: $MODEL${NC}"; exit 1; fi

# ---------- 1. 参数探测（不同版本参数名会变，只传支持的） ----------
HELP="$($BIN --help 2>&1 || true)"
has() { echo "$HELP" | grep -q -- "$1"; }

# ---------- 2. 硬件探测 ----------
GPU_NAME="CPU only"; VRAM_GB="N/A"
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    VRAM_GB=$(awk -v v="$VRAM_MIB" 'BEGIN{printf "%.1f", v/1024}')
fi
RAM_GB=$(free -g | awk '/^Mem:/{print $2}')

# ---------- 3. 端口探测（避开被占用/保留端口） ----------
pick_port() {
    for p in "$@"; do
        if command -v ss >/dev/null 2>&1; then
            ss -ltn 2>/dev/null | grep -qE ":${p}[[:space:]]" && continue
        elif command -v netstat >/dev/null 2>&1; then
            netstat -ltn 2>/dev/null | grep -q ":${p} " && continue
        fi
        echo "$p"; return 0
    done
    echo "${1}"
}
PORT=$(pick_port 8080 8081 9090 18090)

# ---------- 4. 组织参数 ----------
CTX=8192           # 12GB 显存下 14B-Q4 可稳跑 8K；想更长改 16384（KV 占用翻倍）
BATCH=1024; UBATCH=512
THREADS=$(nproc 2>/dev/null || echo 4)
[ "$THREADS" -gt 16 ] && THREADS=16

ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -c "$CTX" -b "$BATCH" -ub "$UBATCH")
has "--n-gpu-layers"   && ARGS+=(-ngl 99)          # 全层卸载到 GPU
has "--cache-type-k"   && ARGS+=(--cache-type-k q8_0 --cache-type-v q8_0)
has "--flash-attn"     && ARGS+=(--flash-attn on)
has "--parallel"       && ARGS+=(--parallel 1)
has "--threads"        && ARGS+=(--threads "$THREADS")
# Qwen3 官方推荐采样参数（固定值）
has "--temp"           && ARGS+=(--temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0)
has "--no-context-shift" && ARGS+=(--no-context-shift)

# ---------- 5. 参数摘要（彩色） ----------
echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN} Qwen3-14B Q4_K_M · 优化参数摘要${NC}"
echo -e "${CYAN}============================================${NC}"
echo -e " GPU      : ${GREEN}${GPU_NAME}${NC}"
echo -e " VRAM     : ${GREEN}${VRAM_GB} GB${NC}    RAM: ${RAM_GB} GB"
echo -e " Port     : ${GREEN}${PORT}${NC}（仅监听 127.0.0.1）"
echo -e " -------------------------------------------"
echo -e " 上下文    : ${CTX}"
echo -e " KV缓存    : q8_0 / q8_0"
echo -e " 批次      : ${BATCH} / ${UBATCH}  并行: 1"
echo -e " GPU层     : 99（全层卸载）"
echo -e " 线程      : ${THREADS}"
echo -e " 采样      : temp=0.6 top-p=0.95 top-k=20 min-p=0 repeat=1.0"
echo -e " 提示      : Agent 客户端自动注入 /no_think"
echo -e " -------------------------------------------"
echo -e " 命令: ${BIN} -m \$(basename "$MODEL") ...（共 ${#ARGS[@]} 段参数）"
echo -e "${YELLOW} 关闭此终端即停止服务。${NC}"
echo -e "${CYAN}============================================${NC}"

# ---------- 6. 中文日志翻译 ----------
translate() {
    local line="$1"
    # llama.cpp 日志全走 stderr；这里逐条替换成中文，错误行标红
    local out="$line"
    out=$(echo "$out" | sed -E \
        -e 's/progress=([0-9.]+)/进度 = /' \
        -e 's/prompt processing/提示处理/g' \
        -e 's/prompt eval time/提示评估耗时/g' \
        -e 's/eval time/生成耗时/g' \
        -e 's/total time/总耗时/g' \
        -e 's/model loaded/模型加载完成/g' \
        -e 's/listening on/正在监听/g' \
        -e 's/offloading/卸载到GPU/g' \
        -e 's/successfully fit params/参数适配成功/g' \
        -e 's/failed to fit params/参数适配失败/g' \
        -e 's/speculative decoding/投机解码/g' \
        -e 's/tokens per second/token每秒/g' \
        -e 's/ms per token/毫秒每token/g')
    if echo "$line" | grep -qiE 'OOM|ErrorOutOfDeviceMemory|got exception|error'; then
        echo -e "${RED}[错误] ${out}${NC}"
    else
        echo -e "${CYAN}[llama]${NC} ${out}"
    fi
}

echo -e "${GREEN}启动中...${NC}"
# 关键：stderr 合并后逐行翻译；不用 set -e，避免把日志当错误
"$BIN" "${ARGS[@]}" 2>&1 | while IFS= read -r line; do translate "$line"; done
EXIT_CODE=${PIPESTATUS[0]}
if [ "$EXIT_CODE" -ne 0 ]; then
    echo -e "${RED}llama-server 退出码 ${EXIT_CODE}，请检查上方日志。${NC}"
    exit "$EXIT_CODE"
fi
