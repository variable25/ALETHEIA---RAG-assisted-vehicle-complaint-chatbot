# Deploying Aletheia on one Azure VM

One small Linux server runs everything in Docker: Postgres with pgvector, the API, the web app and Caddy
(HTTPS). Answers come from Mistral (EU). The question embedding (BGE-M3) runs on the server's CPU, and the
reranker is off. The database is copied from the laptop, where the corpus was embedded on the GPU.

```
Internet --HTTPS--> Caddy --> web (Next.js) --> api (FastAPI, BGE-M3 on CPU) --> db (Postgres + pgvector)
                                                     |--> Mistral API (EU)
                                                     '--> Langfuse (EU, numbers only)
```

Time: about 1–2 hours the first time. Cost: about €35–40 a month while running, about €3–5 a month while
stopped (disk and IP only).

## 1. Create the server (Azure portal)

1. **Resource group:** Resource groups → Create → `aletheia-rg`, region **Germany West Central**.
2. **VM:** Virtual machines → Create → Azure virtual machine:
   - resource group `aletheia-rg`, name `aletheia-vm`, region **Germany West Central**
   - image **Ubuntu Server 24.04 LTS**, size **B2s** (2 vCPU, 4 GB RAM)
   - authentication **SSH public key**, user `azureuser`, let Azure generate the key and **download the .pem**
   - inbound ports **SSH (22), HTTP (80), HTTPS (443)**
   - disk **Standard SSD, 64 GB**
3. **SSH from your IP only:** VM → Networking → the SSH rule → Source: **My IP address**.
4. **DNS name:** VM → Overview → DNS name → Configure → label `aletheia-demo`. The address becomes
   `aletheia-demo.germanywestcentral.cloudapp.azure.com`. It survives stop/start.
5. **Auto-shutdown:** VM → Operations → Auto-shutdown → on, for example 23:00 (this deallocates, so it saves money).
6. **Budget alert:** Cost Management → Budgets → Add → €70, e-mail alert at 100%.

## 2. Connect

```bash
chmod 600 ~/Downloads/aletheia-vm_key.pem
ssh -i ~/Downloads/aletheia-vm_key.pem azureuser@aletheia-demo.germanywestcentral.cloudapp.azure.com
```

## 3. Prepare the server

```bash
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker azureuser
exit                                   # log out and ssh in again, so the docker group applies

sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

git clone https://github.com/variable25/ALETHEIA---RAG-assisted-vehicle-complaint-chatbot.git aletheia
cd aletheia
```

## 4. Secrets

1. Make the admin password hash: `bash infra/scripts/make-admin-hash.sh` (asks for a new password twice).
2. Make random secrets, one per line you need: `openssl rand -hex 32`.
3. Create `.env` in the repository root (`nano .env`), then `chmod 600 .env`. Use **new** values, never the
   laptop's:

```bash
DOMAIN=aletheia-demo.germanywestcentral.cloudapp.azure.com

POSTGRES_DB=aletheia
POSTGRES_USER=aletheia_owner
POSTGRES_PASSWORD=<random>
ALETHEIA_API_DB_PASSWORD=<random>
ALETHEIA_INGEST_DB_PASSWORD=<random>

ACTIVE_CONFIG=hybrid.v4
MISTRAL_API_KEY=<your key>
MISTRAL_CHAT_MODEL=mistral-small-latest
DAILY_SPEND_CAP_EUR=1.00

ADMIN_USERNAME=admin
ADMIN_PASSWORD_HASH='<the hash from step 1, inside single quotes>'
SESSION_SECRET=<random>

LANGFUSE_PUBLIC_KEY=<optional>
LANGFUSE_SECRET_KEY=<optional>
LANGFUSE_HOST=https://cloud.langfuse.com
```

The hash contains `$` signs; the single quotes keep them as they are. The file never leaves the server and is
never committed.

## 5. Copy the database from the laptop

On the laptop (Docker Desktop running), from any folder:

```bash
docker exec aletheia-db-1 pg_dump -U aletheia_owner -Fc aletheia > aletheia.dump
scp -i ~/Downloads/aletheia-vm_key.pem aletheia.dump azureuser@aletheia-demo.germanywestcentral.cloudapp.azure.com:~/aletheia/
```

On the server:

```bash
bash infra/scripts/restore-db.sh aletheia.dump
rm aletheia.dump
```

The script creates the app roles with the server's passwords, restores, removes the laptop's conversations
and test traffic, and prints the counts (179,439 records on the full load).

## 6. Start

```bash
docker compose -f infra/docker-compose.prod.yml --env-file .env up -d --build
docker compose -f infra/docker-compose.prod.yml logs -f api
```

The first build takes 10–20 minutes. The first start downloads BGE-M3 (about 2.3 GB) into the `models`
volume; later starts reuse it. When the log shows `retention_done`, the API is ready (Ctrl+C leaves the log).

## 7. Check

1. `https://<DOMAIN>/api/v1/health` shows `{"status":"ok"}`, with a padlock in the browser.
2. On the site:
   - "Hi" gets the template reply.
   - "Give me all Mercedes-Benz recalls for model year 2021" gets a cited answer ending in "Showing … of 92".
   - "Magst du Fußball?" gets the out-of-scope reply.
3. `/login` → admin. **Configs** shows `hybrid v4` as active.
4. After a few questions, the Mistral console shows cents.

## Monitoring (optional)

Grafana Alloy reads the logs of all containers and sends them to Grafana Cloud (free plan).

1. Create a Grafana Cloud stack in an **EU region**. On its Loki details page, copy the URL and the user number
   and create a token that may write logs.
2. Add to `.env` on the server. The URL must end in `/loki/api/v1/push`:

```bash
LOKI_URL=https://<your-loki-host>/loki/api/v1/push
LOKI_USER=<number>
LOKI_TOKEN=<token>
```

3. Start it and look for errors:

```bash
docker compose -f infra/docker-compose.monitoring.yml --env-file .env up -d
docker compose -f infra/docker-compose.monitoring.yml logs alloy
```

4. In Grafana → Explore → Loki, these queries are a good start:

```logql
{service="api"} | json | message="request"
sum(count_over_time({service="api", level="ERROR"}[5m]))
```

Alert on ERROR lines, not only on 5xx codes: chat answers are streamed, so a question that fails halfway still
has status 200. `/api/v1/ready` answers 503 when the database, the config or the language model is unavailable.

## Sleep and wake

- **Sleep:** portal → VM → **Stop**, and wait for **Stopped (deallocated)**, or
  `az vm deallocate -g aletheia-rg -n aletheia-vm`. Do not shut down from inside the server: Azure keeps
  charging for a VM that is only "Stopped".
- **Wake:** portal → VM → **Start**, or `az vm start -g aletheia-rg -n aletheia-vm`. Docker and every container
  start on their own; after 3–5 minutes `/api/v1/health` answers `ok`.

## Update to a newer version

```bash
cd ~/aletheia && git pull
docker compose -f infra/docker-compose.prod.yml --env-file .env up -d --build
```

## Refresh the NHTSA data (from the laptop)

Data loads do not run on the server: a second embedding model would not fit in 4 GB, so the admin page's
"start" is blocked there. Run the load on the laptop (GPU) and write into the server's database through an
SSH tunnel:

1. Open the tunnel and leave it running:
   `ssh -i ~/Downloads/aletheia-vm_key.pem -N -L 5433:127.0.0.1:5432 azureuser@aletheia-demo.germanywestcentral.cloudapp.azure.com`
2. In another terminal, in the repository on the laptop, create `.env.server` with `POSTGRES_HOST=localhost`,
   `POSTGRES_PORT=5433`, `POSTGRES_DB`, `POSTGRES_USER` and the **server's** `ALETHEIA_INGEST_DB_PASSWORD`, then:
   `uv run --env-file .env.server --package aletheia-data aletheia-ingest`

Only new or changed records are embedded, so a normal refresh takes minutes.

## When something goes wrong

| Symptom | Look at |
|---|---|
| The site does not load | `docker compose -f infra/docker-compose.prod.yml ps`: every service should be `running`/`healthy` |
| No HTTPS certificate | `... logs caddy`: ports 80 and 443 must be open in the VM's Networking, and `DOMAIN` must match the DNS name |
| Answers fail | `... logs api`: a missing `MISTRAL_API_KEY` or the daily spend cap |
| The server feels slow or the API restarts | `free -h`: if the swap is used heavily, resize the VM to B2ms (8 GB) in the portal; the data stays |
