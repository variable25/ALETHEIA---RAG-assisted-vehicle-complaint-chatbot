#!/usr/bin/env bash
# Restores a pg_dump (custom format) of the laptop database into the server's database container.
#   bash infra/scripts/restore-db.sh aletheia.dump
# Steps: start the db, create the two app roles with the server's passwords, restore, remove the laptop's
# conversations and test traffic, clear the active pipeline config (the API then activates ACTIVE_CONFIG on
# its first start), refresh planner statistics and print the counts.
set -euo pipefail

DUMP="${1:?usage: bash infra/scripts/restore-db.sh <file.dump>}"
[ -f "$DUMP" ] || { echo "No such file: $DUMP"; exit 1; }
cd "$(dirname "$0")/../.."
[ -f .env ] || { echo "Create .env in the repository root first (see infra/DEPLOY.md)."; exit 1; }
set -a; . ./.env; set +a
: "${POSTGRES_PASSWORD:?}" "${ALETHEIA_API_DB_PASSWORD:?}" "${ALETHEIA_INGEST_DB_PASSWORD:?}"
DB_NAME="${POSTGRES_DB:-aletheia}"
DB_USER="${POSTGRES_USER:-aletheia_owner}"

compose() { docker compose -f infra/docker-compose.prod.yml --env-file .env "$@"; }
sql() { compose exec -T db psql -v ON_ERROR_STOP=1 -U "$DB_USER" -d "$DB_NAME" "$@"; }

echo "Starting the database..."
compose up -d db
until compose exec -T db pg_isready -U "$DB_USER" -d "$DB_NAME" >/dev/null 2>&1; do sleep 2; done

echo "Creating the app roles..."
sql -v api_pw="$ALETHEIA_API_DB_PASSWORD" -v ingest_pw="$ALETHEIA_INGEST_DB_PASSWORD" <<'SQL'
SELECT 'CREATE ROLE aletheia_api LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aletheia_api') \gexec
SELECT 'CREATE ROLE aletheia_ingest LOGIN' WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aletheia_ingest') \gexec
ALTER ROLE aletheia_api PASSWORD :'api_pw';
ALTER ROLE aletheia_ingest PASSWORD :'ingest_pw';
SQL

echo "Restoring $DUMP (several minutes)..."
# pg_restore exits non-zero for harmless warnings (for example "does not exist" on --clean), so it does not
# stop the script; the counts at the end are the real check.
compose exec -T db pg_restore -U "$DB_USER" -d "$DB_NAME" --clean --if-exists --no-comments < "$DUMP" \
  || echo "pg_restore reported warnings (above). Checking the counts..."

echo "Removing laptop conversations and test traffic, resetting the active config..."
sql <<'SQL'
TRUNCATE messages, conversations, feedback, login_attempts, rate_limit_buckets, llm_costs_daily CASCADE;
UPDATE pipeline_configs SET is_active = false;
ANALYZE;
SQL

echo "Counts:"
sql -c "SELECT (SELECT count(*) FROM records) AS records, (SELECT count(*) FROM chunks) AS chunks, (SELECT count(*) FROM embeddings) AS embeddings, (SELECT version_num FROM alembic_version) AS schema;"
echo "Done. Expected on the full load: 179,439 records and about 179,487 chunks and embeddings."
