FROM python:3.12-slim AS rocm
# torch needs the OpenMP runtime; Triton (e-means GPU assignment kernels) compiles a small C
# launcher at first use, so it needs a C compiler. The slim base ships neither.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
WORKDIR /app
# The AMD wheel (torch + ROCm user space) is not in uv.lock: it comes from AMD's index at an
# exact pin. unsafe-best-match lets uv find that pin on the AMD index while its other
# dependencies resolve from PyPI; the +rocm local version only exists on the AMD index.
RUN uv venv /app/.venv --python /usr/local/bin/python3 \
 && uv pip install --python /app/.venv/bin/python \
    "torch[device-gfx1200]==2.14.0+rocm10.1.0" \
    --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra rocm --inexact --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra rocm --inexact
ENV PATH="/app/.venv/bin:$PATH" OMP_NUM_THREADS=4 EMEANS_DEVICE=auto
RUN useradd -r -u 10001 emeans \
 && mkdir -p /var/cache/triton && chown emeans /var/cache/triton
ENV TRITON_CACHE_DIR=/var/cache/triton
USER emeans
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=3 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/livez',timeout=3)"
CMD ["uvicorn", "emeans_server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM python:3.12-slim AS cpu
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH" OMP_NUM_THREADS=4 EMEANS_DEVICE=cpu
RUN useradd -r -u 10001 emeans
USER emeans
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=3 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/livez',timeout=3)"
CMD ["uvicorn", "emeans_server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
