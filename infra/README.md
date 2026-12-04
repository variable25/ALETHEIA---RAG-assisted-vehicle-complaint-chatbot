# infra/ — Containers and deployment (owner: Lead)

- `docker-compose.yml`: the local stack (Postgres 16 + pgvector) for development.
- `docker-compose.prod.yml`: the one-server production stack (db, api, web, Caddy for HTTPS).
- `docker/`: `api.Dockerfile` (FastAPI with CPU PyTorch) and `web.Dockerfile` (Next.js standalone).
- `Caddyfile`: HTTPS, security headers, and the block on starting data loads on the server.
- `scripts/`: `restore-db.sh` (copy the laptop database to the server) and `make-admin-hash.sh`.
- `DEPLOY.md`: step-by-step deployment on an Azure VM, sleep/wake, updates and data refresh.
