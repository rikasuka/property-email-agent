@echo off
REM ============================================================
REM  Multilingual Property Email Agent - Windows one-click launcher
REM  Double-click: check environment -> self-check -> launch Streamlit
REM ============================================================
chcp 65001 >nul
cd /d "%~dp0"

REM ---- Offline-deterministic: forbid runtime model downloads (prevents flake/hang on a demo machine with no network) ----
REM Chroma's vector-recall ONNX embedding uses its own cache (~/.cache/chroma), unaffected;
REM cross-encoder rerank is off by default (ENABLE_RERANK unset), and even if accidentally enabled
REM it fails fast when offline -> graceful degradation.
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1

REM ---- ChromaDB telemetry: silence the posthog "capture() takes ..." startup warning ----
REM chroma_telemetry_impl= (empty) disables the product telemetry client in chromadb 1.5.x;
REM ANONYMIZED_TELEMETRY=False covers the legacy 0.5.x line. Both are harmless no-ops if ignored.
set chroma_telemetry_impl=
set ANONYMIZED_TELEMETRY=False

echo ============================================================
echo  Multilingual Property Email Agent - one-click launch
echo ============================================================

REM ---- 1. Python check ----
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found. Install Python 3.12+ and add it to PATH.
    pause
    exit /b 1
)

REM ---- 2. Virtual environment (create if absent) ----
if not exist ".venv\Scripts\activate.bat" (
    echo [init] Creating virtual environment .venv ...
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"

REM ---- 3. Install dependencies (skipped if already installed) ----
echo [init] Checking dependencies ...
python -m pip install -q -r requirements.txt

REM ---- 4. Load .env (use it if present, otherwise rule mode) ----
if exist ".env" (
    echo [config] Loading .env
) else (
    echo [config] No .env found; will run in rule mode (deterministic, full pipeline runnable)
    echo        For a real LLM: copy .env.example to .env and fill in OPENAI_API_KEY
)

REM ---- 5. Knowledge base (seed if no faq jsonl present) ----
REM Check for ANY faq/*.jsonl (not a fixed filename): the project has shipped both
REM categorized files (Rent.jsonl/Repair.jsonl) and a single knowledge.jsonl at different
REM times. seed_data.py clears faq/cases/templates before writing, so re-seeding is safe and
REM also heals a stale mixed layout that would otherwise trigger chromadb's
REM "Expected IDs to be unique" -> silent BM25-only degradation.
dir /b "data\faq\*.jsonl" >nul 2>nul
if errorlevel 1 (
    echo [init] Generating sample knowledge base ...
    python scripts\seed_data.py
)

REM ---- 6. Pre-flight self-check ----
echo.
echo ============================================================
echo  Pre-flight self-check
echo ============================================================
python verify_demo.py
if errorlevel 1 (
    echo.
    echo [WARN] A self-check item failed, but launch can still be attempted (cached mode is a fallback).
    choice /c yn /m "Continue launching Streamlit"
    if errorlevel 2 exit /b 1
)

REM ---- 7. Launch Streamlit ----
echo.
echo ============================================================
echo  Launching Streamlit (browser will open http://localhost:8501)
echo  Press Ctrl+C to stop
echo ============================================================
echo  TIP: for commercial-grade front/back separation, run the FastAPI backend in a
echo  second terminal (run_backend.bat), then relaunch this with API_BASE_URL set:
echo      set API_BASE_URL=http://127.0.0.1:8000  ^&^& streamlit run app.py
echo  (see DEPLOY.md §B.8). Without API_BASE_URL, the UI runs the graph in-process.
echo ============================================================
streamlit run app.py

pause
