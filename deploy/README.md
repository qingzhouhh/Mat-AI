# Docker Compose 部署说明

本目录提供容器化迁移骨架，用于验证服务边界与前后的接口兼容性。它不是完整视觉资产的
单命令安装包；首次本机部署请优先使用根目录的
[`docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md`](../docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
和 `scripts/local_stack.sh`。

当前 Compose 骨架包含：

- `agent-api`；
- `agent-worker-cpu`、`agent-worker-model`、`agent-worker-vision`、`agent-worker-gpu`；
- `materials-calc`、`materials-document`、`matcurvs` 等 Streamable HTTP MCP 服务；
- 可选的 PostgreSQL、Redis 和 MinIO profile。

宿主机部署脚本已经按四类资源 Worker 启动，并把 MCP、OCR 和 Plottracer 作为共享常驻进程。
其中 `materials-literature` 和 `matcurvs` 默认 shared-only，避免 Worker 在进程内重复加载
模型。当前任务库仍使用 SQLite，Artifact 仍使用本地内容寻址文件系统；PostgreSQL、Redis
和 MinIO 只在迁移配置中使用，不会被自动替换为当前实现。

检查 YAML：

```bash
python - <<'PY'
import yaml
yaml.safe_load(open("deploy/docker-compose.yml"))
print("ok")
PY
```

启动 Compose：

```bash
docker compose -f deploy/docker-compose.yml up --build
```

正式对外部署前还需要：

- 带鉴权的反向代理；
- 密钥管理；
- 固定镜像 digest；
- PostgreSQL/MinIO 相关代码迁移；
- Worker 资源队列；
- 备份与数据保留策略。
