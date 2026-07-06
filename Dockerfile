# Full image: pre-fetches the BGE reranker + bge-m3 + chromadb ONNX embedding into an image
# layer so the runtime boots into real multilingual reranking with NO first-run download.
# See DOCKER.md for the layer rationale and the slim-image opt-out.
#
# Python 3.12 (developed on 3.12.3; client verified on 3.12.10). linux/amd64.

FROM python:3.12-slim

# ---- Build-time env (no offline flags here: prefetch NEEDS the network) ----
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_CACHE=/opt/hf-cache

WORKDIR /app

# ---- 1. System packages -----------------------------------------------------------
# No build-essential: chroma-hnswlib 1.x ships manylinux wheels on Linux (the MSVC requirement
# is Windows-only — see DEPLOY.md §7). gcc/g++ cover the occasional native wheel (grpcio/bcrypt);
# curl is kept as a fallback healthcheck probe (the compose healthcheck uses python urllib instead).
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# ---- 2. torch CPU-only (BEFORE the lock file) -------------------------------------
# requirements-lock.txt pins torch==2.6.0 but does NOT carry the +cpu suffix, so a plain
# `pip install -r requirements-lock.txt` pulls the CUDA build plus nvidia-cuda-*-cu12 (~1.8 GB
# of GPU kernels this CPU-only demo never uses). Installing the CPU wheel first makes pip see
# torch as already-satisfied when it processes the lock, shaving ~1.8 GB off the image.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0

# ---- 3. Python dependencies -------------------------------------------------------
# NOTE: requirements-lock.txt is NOT used in the Docker build. It was generated via `pip freeze`
# against a miniconda environment and embeds 33 conda-system packages as file:///C:/b/abs_...
# local paths (anaconda-anon-usage, conda, boltons, archspec, certifi, ...) that exist only on
# the original Windows build host. Those paths do not exist in a Linux container, so
# `pip install -r requirements-lock.txt` aborts with "No such file or directory". The lock file is
# kept for Windows-host reproducibility (where the paths resolve) but is not portable. The Linux
# image therefore installs from requirements.txt (portable >= ranges) + the CPU torch pin above.
# A truly portable lock (pip-tools / uv lock) is tracked as a follow-up — see DOCKER.md §9.
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- 4. Model prefetch (independent layer; hash depends only on lock + model names) -
# Downloads the 3 heavy models so HF_HUB_OFFLINE=1 at runtime finds them on disk. This layer
# is placed BEFORE `COPY . .` so editing app code NEVER re-downloads the ~4.5 GB of weights.
# Only the prefetch script is COPYed here; all of its imports (sentence_transformers /
# FlagEmbedding / chromadb) are third-party libs already installed in layer 3, so NO src/ is
# needed yet — keeping this layer independent of business-code changes.
COPY scripts/prefetch_models.py scripts/prefetch_models.py
RUN python scripts/prefetch_models.py

# ---- 5. Business code (most-frequently-changed layer, last) -----------------------
COPY . .

# ---- 6. Runtime env: OFFLINE (models are baked in) + telemetry silence ------------
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    chroma_telemetry_impl= \
    ANONYMIZED_TELEMETRY=False

EXPOSE 8000 8501

# Default entry: the backend. Compose overrides `command:` for the frontend service.
# Inlined as `sh -c` (NOT a .sh file) to sidestep the Windows-CRLF-vs-Linux-LF trap that would
# surface as `exec format error` with no actionable message — the single most common reason a
# freshly-delivered image fails to start on a Japanese client's machine.
# Startup order: seed knowledge base (idempotent) -> build BM25/chroma index (warms the ONNX
# embedding + chroma client so the first demo request is fast) -> serve.
CMD ["sh", "-c", "python scripts/seed_data.py && python -c \"import src.rag as r; r.build_index()\" && python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --workers 1"]
