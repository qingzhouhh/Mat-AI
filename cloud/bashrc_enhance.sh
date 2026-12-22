# ============================================================================
# 终端增强配置 —— 追加到 ~/.bashrc 末尾（不要覆盖原文件）
# 作用：彩色提示符 + 自动补齐 + 常用别名 + 历史增强
# 生效：source ~/.bashrc   或重新登录
# 适用：Ubuntu 22.04 bash（AutoDL 实测）
# ============================================================================

# 只在交互式 shell 生效（避免 scp/ssh 非交互执行时报错）
case $- in
    *i*) ;;
      *) return ;;
esac

# ---------- 1. 基础颜色 ----------
if [ -x /usr/bin/dircolors ]; then
    eval "$(dircolors -b)"                 # ls 按文件类型着色
    alias ls='ls --color=auto'
    alias grep='grep --color=auto'
    alias fgrep='fgrep --color=auto'
    alias egrep='egrep --color=auto'
fi
export LESS_TERMCAP_mb=$'\E[01;31m'        # man 手册颜色
export LESS_TERMCAP_md=$'\E[01;38;5;74m'
export LESS_TERMCAP_me=$'\E[0m'

# ---------- 2. 彩色提示符（含 git 分支）----------
# 加载 git 分支提示函数（来自 bash-completion 包）
if [ -f /usr/share/git-core/contrib/completion/git-prompt.sh ]; then
    . /usr/share/git-core/contrib/completion/git-prompt.sh
    GIT_PS1_SHOWDIRTYSTATE=1               # 显示 * (有改动) + (已暂存)
    GIT_PS1_SHOWUNTRACKEDFILES=1           # 显示 % (未跟踪)
fi
__git_branch() { type __git_ps1 >/dev/null 2>&1 && __git_ps1 ' (%s)'; }

# PS1 结构：绿色 用户@主机 : 蓝色 路径 [黄色 git分支] $ 
# \u 用户  \h 主机  \w 当前路径  \$ 普通用户$ / root#
PS1='\[\033[01;32m\]\u@\h\[\033[00m\]:\[\033[01;34m\]\w\[\033[01;33m\]$(__git_branch)\[\033[00m\]\$ '

# ---------- 3. 自动补齐（关键）----------
if ! shopt -oq posix; then
    if [ -f /usr/share/bash-completion/bash_completion ]; then
        . /usr/share/bash-completion/bash_completion
    elif [ -f /etc/bash_completion ]; then
        . /etc/bash_completion
    fi
fi
# 增强补齐行为
shopt -s autocd          # 输入目录名直接 cd
shopt -s cdspell         # cd 路径拼错自动纠正
shopt -s dirspell        # 补齐时纠正目录拼写
shopt -s globstar        # ** 递归匹配
bind 'set completion-ignore-case on' 2>/dev/null     # 补齐忽略大小写
bind 'set show-all-if-ambiguous on' 2>/dev/null      # 歧义时直接列出候选

# ---------- 4. 可视化别名 ----------
alias ll='ls -alFh --time-style=long-iso'
alias la='ls -A'
alias l='ls -CF'
alias tree='ls -R | grep ":$" | sed -e "s/:$//" -e "s/[^-][^\/]*\//--/g" -e "s/^/   /" -e "s/-/|/"'
alias df='df -h'
alias du='du -h'
alias free='free -h'
alias ports='ss -tulanp'
alias ..='cd ..'
alias ...='cd ../..'
alias h='history'
alias cls='clear'

# nvidia-smi 常用（GPU 服务器）
alias gpu='nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv'

# ---------- 5. 历史记录增强 ----------
export HISTSIZE=10000
export HISTFILESIZE=20000
export HISTCONTROL=ignoredups:erasedups      # 去掉连续/全部重复
export HISTIGNORE='ls:ll:cd:pwd:exit'       # 不记录无意义命令
shopt -s histappend                         # 追加而非覆盖历史

# ---------- 6. 其他体验 ----------
export EDITOR=vim
export LANG=en_US.UTF-8                     # 避免中文乱码
alias python='python3'
alias pip='pip3'
