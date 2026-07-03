#!/usr/bin/env bash
# ============================================================
# property-email-agent - FastAPI backend launcher (Linux/macOS)
# Starts the REST API layer: Streamlit(frontend) -> FastAPI(this) -> LangGraph
#
# Run in a SECOND terminal alongside streamlit run app.py. To make the Streamlit
# UI talk to this backend, set API_BASE_URL first, e.g.:
#     export API_BASE_URL=http://127.0.0.1:8000
#     streamlit run app.py
# Without API_BASE_URL the UI runs the graph in-process (standalone offline demo).
# ============================================================
set -euo pipefail
cd "$(dirname "$0")"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
# ChromaDB telemetry suppression (DEPLOY.md §6.8)
export chroma_telemetry_impl= ANONYMIZED_TELEMETRY=False

echo "============================================================"
echo " property-email-agent - FastAPI backend"
echo "============================================================"

# venv (reuse the same .venv as the frontend)
if [ ! -f ".venv/bin/activate" ]; then
  echo "[init] Creating virtual environment .venv ..."
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[init] Checking dependencies ..."
python -m pip install -q -r requirements.txt

if [ -f ".env" ]; then
  echo "[config] .env present (load it before this script if you want it applied)"
else
  echo "[config] No .env found; backend runs in deterministic rule mode (no key needed)."
fi

# Seed the knowledge base if empty (mirrors run_demo.bat)
if ! ls data/faq/*.jsonl >/dev/null 2>&1; then
  echo "[init] Generating sample knowledge base ..."
  python scripts/seed_data.py
fi

PORT="${BACKEND_PORT:-8000}"
echo
echo " Backend starting on http://127.0.0.1:${PORT}  (Ctrl+C to stop)"
echo " Health check: http://127.0.0.1:${PORT}/api/health"
echo " NOTE: --workers 1 is REQUIRED (DEPLOY.md §6.7). Multi-worker needs a Postgres checkpointer."
echo "============================================================"
python -m uvicorn backend.app:app --host 0.0.0.0 --port "$PORT" --workers 1
