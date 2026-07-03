@echo off
REM ============================================================
REM  property-email-agent - FastAPI backend launcher (Windows)
REM  Starts the REST API layer: Streamlit(frontend) -> FastAPI(this) -> LangGraph
REM
REM  Run in a SECOND terminal alongside run_demo.bat / streamlit run app.py.
REM  To make the Streamlit UI talk to this backend, set API_BASE_URL first, e.g.:
REM     set API_BASE_URL=http://127.0.0.1:8000
REM     streamlit run app.py
REM  Without API_BASE_URL the UI runs the graph in-process (standalone offline demo).
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0"

REM ---- Offline-deterministic model downloads (same defaults as run_demo.bat) ----
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1

REM ---- ChromaDB telemetry suppression (see DEPLOY.md §6.8) ----
set chroma_telemetry_impl=
set ANONYMIZED_TELEMETRY=False

echo ============================================================
echo  property-email-agent - FastAPI backend
echo ============================================================

REM ---- 1. Python check ----
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found. Install Python 3.12+ and add it to PATH.
    pause
    exit /b 1
)

REM ---- 2. Virtual environment (reuse the same .venv as the frontend) ----
if not exist ".venv\Scripts\activate.bat" (
    echo [init] Creating virtual environment .venv ...
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"

REM ---- 3. Dependencies (FastAPI/uvicorn are real deps in requirements.txt) ----
echo [init] Checking dependencies ...
python -m pip install -q -r requirements.txt

REM ---- 4. Load .env if present ----
if exist ".env" (
    echo [config] Loading .env
) else (
    echo [config] No .env found; backend runs in deterministic rule mode (no key needed).
)

REM ---- 5. Seed the knowledge base if empty (mirrors run_demo.bat) ----
dir /b "data\faq\*.jsonl" >nul 2>nul
if errorlevel 1 (
    echo [init] Generating sample knowledge base ...
    python scripts\seed_data.py
)

REM ---- 6. Launch uvicorn (SINGLE worker: SqliteSaver checkpointer is single-instance) ----
echo.
echo  Backend starting on http://127.0.0.1:8000  (Ctrl+C to stop)
echo  Health check: http://127.0.0.1:8000/api/health
echo  NOTE: --workers 1 is REQUIRED (DEPLOY.md §6.7). Multi-worker needs a Postgres checkpointer.
echo ============================================================
set PORT=8000
if defined BACKEND_PORT set PORT=%BACKEND_PORT%
python -m uvicorn backend.app:app --host 0.0.0.0 --port %PORT% --workers 1

pause
