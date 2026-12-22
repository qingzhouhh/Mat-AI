# Container Deployment Skeleton

This Compose file defines the service boundaries needed by the local Agent
prototype. It is not yet the final production deployment.

Current services:

- `agent-api`;
- CPU `agent-worker-cpu`;
- model `agent-worker-model`;
- vision `agent-worker-vision`;
- GPU `agent-worker-gpu` (legacy single-worker compatibility remains in the Compose skeleton);
- materials-calc, document and MatCurvs Streamable HTTP MCP;
- optional PostgreSQL, Redis and MinIO profiles.

The host-side `scripts/local_stack.sh` deployment already runs the four
resource-specific workers. MCP servers and the OCR/Plottracer Unix-socket
services are shared resident processes; `materials-literature` and `matcurvs`
are marked shared-only by default so workers cannot silently duplicate their
model weights in-process. The Compose file is still a migration skeleton and
has not yet been converted to production service discovery for separate
worker/MCP containers.

The current application code still uses SQLite for jobs and the local
content-addressed filesystem for artifacts. PostgreSQL, Redis and MinIO are
reserved for the migration phase and are not silently substituted.

Validate YAML:

```bash
python - <<'PY'
import yaml
yaml.safe_load(open("deploy/docker-compose.yml"))
print("ok")
PY
```

Start local services:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

Production exposure still requires:

- authenticated reverse proxy;
- secrets management;
- pinned image digests;
- PostgreSQL/MinIO code migration;
- worker resource queues;
- backup and retention policy.
