# Docker Compose 说明

这里的 Compose 配置用于测试容器化部署和接口兼容性，不是安装完整视觉能力的单条命令。第一次在本机部署，优先使用 [部署指南](../docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md) 和 `scripts/local_stack.sh`。

当前 Compose 骨架包含：

- `agent-api`；
- `agent-worker-cpu`、`agent-worker-model`、`agent-worker-vision`、`agent-worker-gpu`；
- `materials-calc`、`materials-document`、`matcurvs` 等 Streamable HTTP MCP 服务；
- 可选的 PostgreSQL、Redis 和 MinIO。

宿主机部署脚本会启动四类 Worker，并把 MCP、OCR 和 Plottracer 作为共享常驻进程。其中 `materials-literature` 和 `matcurvs` 默认只作为共享服务，避免每个 Worker 重复加载模型。当前任务仍保存在 SQLite，结果文件仍放在本地；PostgreSQL、Redis 和 MinIO 只用于后续迁移测试，不会自动接管现有实现。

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
