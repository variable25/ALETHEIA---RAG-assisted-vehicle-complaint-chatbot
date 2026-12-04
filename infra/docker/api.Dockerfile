# API image for a CPU server (no GPU). Build from the repository root:
#   docker build -f infra/docker/api.Dockerfile .
# The lock file pins the CUDA build of PyTorch; here the same version is installed from the CPU index instead,
# which keeps the image about 3 GB smaller. Model weights are not baked in: they download into the /models
# volume on the first start (BGE-M3, about 2.3 GB) and stay there.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    HF_HOME=/models \
    EMBEDDING_DEVICE=cpu

WORKDIR /app

# Dependencies first (cached layer): pinned versions from uv.lock, without the CUDA packages.
COPY pyproject.toml uv.lock .python-version ./
COPY model/pyproject.toml model/pyproject.toml
COPY data/pyproject.toml data/pyproject.toml
COPY backend/pyproject.toml backend/pyproject.toml
COPY qa/pyproject.toml qa/pyproject.toml
RUN uv export --frozen --no-dev --package aletheia-api --no-hashes --no-annotate --no-header --no-emit-workspace -o /tmp/api.txt \
 && uv export --frozen --no-dev --package aletheia-model --extra local --extra tracing --no-hashes --no-annotate --no-header --no-emit-workspace -o /tmp/model.txt \
 && cat /tmp/api.txt /tmp/model.txt | grep -vE '^(torch|triton|nvidia-|cuda-)' | sort -u > /tmp/requirements.txt \
 && uv venv /app/.venv \
 && uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu \
 && uv pip install -r /tmp/requirements.txt

# The project code: configs and prompts are read from model/, the eval test sets from qa/testsets.
COPY model model
COPY data data
COPY backend backend
COPY qa/testsets qa/testsets
RUN uv pip install --no-deps ./model ./data ./backend

RUN useradd --create-home --uid 10001 app && mkdir -p /models /app/qa/runs && chown -R app /models /app/qa/runs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4)"
CMD ["uvicorn", "aletheia_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
