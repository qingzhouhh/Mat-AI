#!/usr/bin/env bash
# ============================================================================
# 云端一键部署：llama.cpp CUDA + Qwen3-14B-Q4_K_M
# 适用：Ubuntu 22.04/24.04 + NVIDIA 驱动（CUDA 12.x），RTX 3080 Ti 12GB
# 用法：把整个 cloud/ 目录上传到云服务器，然后 bash cloud/setup_cloud.sh
# 所有下载走国内加速；脚本可重复执行（幂等，已存在会跳过）
# ============================================================================
set -euo pipefail

INSTALL_DIR="${HOME}/local-llama"
MODEL_REPO="Qwen/Qwen3-14B-GGUF"
MODEL_FILE="Qwen3-14B-Q4_K_M.gguf"
# 经实测的官方预编译包（自带 CUDA runtime，不依赖系统 CUDA 版本，只要驱动够新）
# CUDA 版发两个包，必须都下：主程序包(含llama-server) + 运行库包(含.so)
LLAMA_TAG="b13099"
LLAMA_ARCHIVES=(
  "llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
  "cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
LLAMA_BASE_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/"
# GitHub 加速代理前缀（直连失败时自动切换）
MIRRORS=("" "https://ghproxy.net/" "https://gh-proxy.org/" "https://ghfast.top/")

echo "============================================"
echo " 云端 llama.cpp 部署 · Qwen3-14B Q4_K_M"
echo "============================================"

# ---------- 1. 硬件体检 ----------
echo -e "\n[1/5] 硬件体检"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "显存: $(awk -v v="$VRAM_MIB" 'BEGIN{printf "%.1f", v/1024}') GB"
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    # CUDA 12.8 runtime 需要驱动 >= 570；低版本提示换 CUDA 12.4 包
    if [ "$(printf '%s\n' "$DRIVER" "570.0" | sort -V | head -1)" = "$DRIVER" ] && [ "$DRIVER" != "570.0" ]; then
        echo "⚠️ 驱动 $DRIVER 较旧，CUDA 12.8 包可能不可用；"
        echo "   请在 https://github.com/ggml-org/llama.cpp/releases/tag/${LLAMA_TAG}"
        echo "   改用 cuda-12.4 版本，或升级 NVIDIA 驱动到 570+。"
    fi
else
    echo "⚠️ 未找到 nvidia-smi：没有 NVIDIA GPU 或驱动未装。脚本将继续下载 CPU 版。"
fi
echo "内存: $(free -h | awk '/^Mem:/{print $2}')"
echo "磁盘剩余: $(df -h "${HOME}" | awk 'NR==2{print $4}')"

mkdir -p "${INSTALL_DIR}/bin" "${INSTALL_DIR}/models"

# ---------- 2. 下载 llama-server 二进制 ----------
echo -e "\n[2/5] 下载 llama.cpp 预编译包"
if [ -x "${INSTALL_DIR}/bin/llama-server" ]; then
    echo "已存在 llama-server，跳过下载。"
else
    for archive in "${LLAMA_ARCHIVES[@]}"; do
        OK=0
        for prefix in "${MIRRORS[@]}"; do
            url="${prefix}${LLAMA_BASE_URL}${archive}"
            echo "尝试: ${url:0:80}..."
            if curl -fL --retry 2 --connect-timeout 15 -o "/tmp/${archive}" "$url"; then
                OK=1; echo "下载成功: ${archive}"; break
            fi
        done
        [ "$OK" = 1 ] || { echo "❌ 所有镜像均失败：${archive}（主程序包与运行库包缺一不可）"; exit 1; }
        tar -xzf "/tmp/${archive}" -C "${INSTALL_DIR}/bin" --strip-components=1
    done
    chmod +x "${INSTALL_DIR}/bin/llama-server" 2>/dev/null || true
    echo "二进制已解压到 ${INSTALL_DIR}/bin/（主程序 + CUDA 运行库）"
fi
"${INSTALL_DIR}/bin/llama-server" --version 2>&1 | head -2 || true

# ---------- 3. 下载模型（HF-Mirror 优先） ----------
echo -e "\n[3/5] 下载模型 ${MODEL_FILE}（约 8GB）"
if [ -s "${INSTALL_DIR}/models/${MODEL_FILE}" ]; then
    echo "模型已存在: $(du -h "${INSTALL_DIR}/models/${MODEL_FILE}" | cut -f1)"
else
    if command -v hf >/dev/null 2>&1 || command -v huggingface-cli >/dev/null 2>&1; then
        echo "使用 HF-Mirror 下载（国内 10-20MB/s）"
        export HF_ENDPOINT=https://hf-mirror.com
        if command -v hf >/dev/null 2>&1; then
            hf download "$MODEL_REPO" "$MODEL_FILE" --local-dir "${INSTALL_DIR}/models"
        else
            huggingface-cli download "$MODEL_REPO" "$MODEL_FILE" --local-dir "${INSTALL_DIR}/models"
        fi
    else
        echo "未安装 huggingface-cli，用 curl 直连 HF-Mirror 下载:"
        echo "  curl -fL -C - -o '${INSTALL_DIR}/models/${MODEL_FILE}' \\"
        echo "    'https://hf-mirror.com/${MODEL_REPO}/resolve/main/${MODEL_FILE}'"
        echo "装好 huggingface_hub 后重跑本脚本即可自动续传: pip install -U huggingface_hub"
        exit 1
    fi
fi
ls -lh "${INSTALL_DIR}/models/${MODEL_FILE}" 2>/dev/null || true

# ---------- 4. 生成启动脚本 ----------
echo -e "\n[4/5] 生成优化启动脚本"
SCRIPT_SRC="$(cd "$(dirname "$0")" && pwd)/run-qwen3-14b.sh"
if [ -f "$SCRIPT_SRC" ]; then
    cp "$SCRIPT_SRC" "${INSTALL_DIR}/run-qwen3-14b.sh"
    chmod +x "${INSTALL_DIR}/run-qwen3-14b.sh"
    echo "已复制: ${INSTALL_DIR}/run-qwen3-14b.sh"
else
    echo "⚠️ 未找到 run-qwen3-14b.sh，请把 cloud/ 目录完整上传。"
fi

# ---------- 5. 完成 ----------
echo -e "\n[5/5] 部署完成"
echo "安装目录: ${INSTALL_DIR}"
echo "模型文件: ${INSTALL_DIR}/models/${MODEL_FILE}"
echo ""
echo "下一步："
echo "  1) 启动服务:  bash ${INSTALL_DIR}/run-qwen3-14b.sh"
echo "  2) 本地建隧道: ssh -N -L 8081:127.0.0.1:8080 user@你的云服务器IP"
echo "  3) 本地切云端: 在 D:\\Mat-AI 运行 cloud\\use_cloud.bat"
echo "  4) 验证: python scripts/demo_cli.py（问 SiO2 摩尔质量，看是否走 14B）"
