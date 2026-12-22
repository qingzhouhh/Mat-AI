#!/usr/bin/env bash
# ============================================================================
# 服务器环境一键脚本（AutoDL Ubuntu 22.04 实测）
# 做四件事：zsh → Codex CLI → Python 依赖 → 项目目录软链
# 用法：bash cloud/setup_env.sh     （已做过的步骤会自动跳过，幂等）
# 注意：所有大文件放 /root/autodl-tmp，系统盘只有 30GB
# ============================================================================
set -uo pipefail
DATA="/root/autodl-tmp"
APP="${DATA}/Mat-AI"

info() { echo -e "\033[0;32m[OK]\033[0m $*"; }
warn() { echo -e "\033[1;33m[WARN]\033[0m $*"; }

echo "============================================"
echo " 服务器环境部署 · zsh + Codex + Python + MCP"
echo "============================================"

# ---------- 0. 硬件体检 ----------
echo -e "\n[0/4] 硬件体检"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    # 驱动 >= 570 可直接用 CUDA 12.8 runtime 包
    if awk -v d="$DRIVER" 'BEGIN{exit !(d+0 >= 570)}'; then
        info "驱动 $DRIVER >= 570，CUDA 12.8 包可用"
    else
        warn "驱动 $DRIVER < 570，llama.cpp 请改用 cuda-12.4 二进制包（见手册 §12 坑 2）"
    fi
else
    warn "nvidia-smi 不可用（无 GPU 或驱动未装）"
fi
echo "内存: $(free -h | awk '/^Mem:/{print $2}')"
echo "系统盘剩余: $(df -h / | awk 'NR==2{print $4}')  数据盘剩余: $(df -h "$DATA" | awk 'NR==2{print $4}')"

# ---------- 1. zsh ----------
echo -e "\n[1/4] 安装 zsh + oh-my-zsh（可选，shell 体验）"
if command -v zsh >/dev/null 2>&1; then
    info "zsh 已安装: $(zsh --version)"
else
    apt-get update -qq
    apt-get install -y -qq zsh git curl wget unzip net-tools htop >/dev/null
    # oh-my-zsh 非交互安装（网络失败不影响后续）
    RUNZSH=no CHSH=no sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" 2>/dev/null \
        && info "oh-my-zsh 已安装" || warn "oh-my-zsh 安装失败（不影响功能，可跳过）"
    chsh -s "$(command -v zsh)" 2>/dev/null && info "默认 shell 已切为 zsh（重新登录生效）" || true
fi

# ---------- 2. Codex CLI ----------
echo -e "\n[2/4] 安装 Codex CLI"
if command -v codex >/dev/null 2>&1; then
    info "Codex 已安装: $(codex --version 2>&1 | head -1)"
else
    # 官方独立安装脚本（不依赖 Node.js；国内若慢可后续用 npm 方式）
    if curl -fsSL --connect-timeout 15 https://chatgpt.com/codex/install.sh | sh; then
        info "Codex 安装完成，请重新打开终端"
    else
        warn "官方脚本失败，尝试 npm 方式（需 Node.js）"
        command -v npm >/dev/null 2>&1 && npm install -g @openai/codex \
            || warn "npm 也不可用，请先 apt install nodejs npm"
    fi
fi
echo "  登录方式（无浏览器的 SSH 服务器）：codex login → 选 Device Code；或 export OPENAI_API_KEY=xxx"
echo "  验证登录: codex login status"

# ---------- 3. Python 依赖 ----------
echo -e "\n[3/4] 安装 Python 依赖"
cd "$APP" 2>/dev/null || { warn "找不到 $APP，请先 scp 项目代码到数据盘"; exit 1; }
if [ -d .venv ]; then
    info "venv 已存在"
else
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
# 走国内镜像加速（pip 直连常停滞，本项目踩过坑）
pip install -q -i https://repo.huaweicloud.com/repository/pypi/simple/ -r requirements.txt \
    && info "Python 依赖安装完成" || warn "镜像安装失败，请手动 pip install -r requirements.txt"
python -c "import mcp, httpx, numpy, sklearn; print('  依赖自检: OK')" 2>&1

# ---------- 4. MCP 配置 ----------
echo -e "\n[4/4] 配置 Codex 的 MCP servers"
mkdir -p ~/.codex
if [ -f "$APP/cloud/codex-mcp-config.toml" ]; then
    # 幂等：已含 matcurvs 配置则不覆盖
    if grep -q "mcp_servers.matcurvs" ~/.codex/config.toml 2>/dev/null; then
        info "Codex MCP 配置已存在，跳过"
    else
        cat "$APP/cloud/codex-mcp-config.toml" >> ~/.codex/config.toml
        info "MCP 配置已追加到 ~/.codex/config.toml"
    fi
else
    warn "找不到 cloud/codex-mcp-config.toml，请确认项目上传完整"
fi

echo -e "\n============================================"
echo " 环境部署完成。下一步："
echo "  1) 登录 Codex: codex login（Device Code）"
echo "  2) 验证 MCP: codex → 输入 /mcp，应看到 5 个 server"
echo "  3) 跑可靠性演示: python scripts/mcp_reliability_demo.py"
echo "  4) 起模型服务: bash ${DATA}/local-llama/run-qwen3-14b.sh"
echo "============================================"
