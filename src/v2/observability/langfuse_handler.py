"""Trace backend: Langfuse (if installed + has key/host) or local JSONL (always available, demo default).

Why keep a local backend: v1 had zero tracing, so silent degradation paths were invisible.
The Langfuse self-hosted stack is heavy (Postgres + containers) and most likely not running
on this machine; but the value of tracing is "recording the prompt fingerprint + result +
latency + whether it degraded for every LLM call", which local JSONL can demonstrate and is
always available. Langfuse is "stronger when wired up", not "no trace without it" — this is
a targeted optimization (we don't depend on a stack that won't fit, just to show off).

Honest boundary: local JSONL is not tamper-evident (that's A14's job); it is just
trace/observability — append-only + a thread lock, not tamper-proof.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import threading
import time


class TraceSpan:
    __slots__ = ("method", "sha8", "args_summary", "backend", "t0")

    def __init__(self, method: str, sha8: str, args_summary: str, backend: str):
        self.method = method
        self.sha8 = sha8
        self.args_summary = args_summary
        self.backend = backend
        self.t0 = time.perf_counter()


def _default_trace_path() -> str:
    d = os.getenv("LOG_DIR") or os.getenv("V2_TRACE_DIR") or "reports"
    return os.path.join(d, "v2_trace.jsonl")


class LocalTraceHandler:
    """Local JSONL trace: append-only, thread-safe. Always available (demo default backend)."""

    name = "local"

    def __init__(self, path: str | None = None):
        self._path = path or _default_trace_path()
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(self._path)), exist_ok=True)

    def start(self, method: str, sha8: str, args_summary: str) -> TraceSpan:
        return TraceSpan(method, sha8, args_summary, self.name)

    def end(self, span: TraceSpan, result) -> None:
        rec = {
            "ts": _dt.datetime.now().isoformat(timespec="seconds"),
            "method": span.method,
            "prompt_sha8": span.sha8,
            "args_summary": span.args_summary,
            "ok": bool(getattr(result, "ok", False)),
            "degraded": bool(getattr(result, "degraded", False)),
            "latency_ms": round((time.perf_counter() - span.t0) * 1000, 1),
            "note": getattr(result, "note", ""),
            "backend": span.backend,
        }
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


class LangfuseHandler:
    """Real Langfuse integration. Missing SDK/keys or init failure -> auto-fallback to local handler.

    Dual-write: when Langfuse receives the event, a copy is also kept in local JSONL (for demo/fallback).
    """

    name = "langfuse"

    def __init__(self):
        from .. import config
        self._local = LocalTraceHandler()
        self._lf = None
        try:
            if not (config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY):
                raise RuntimeError("langfuse keys not set")
            from langfuse import Langfuse  # type: ignore
            self._lf = Langfuse(public_key=config.LANGFUSE_PUBLIC_KEY,
                                secret_key=config.LANGFUSE_SECRET_KEY,
                                host=config.LANGFUSE_HOST)
        except Exception:
            self._lf = None

    @property
    def effective(self) -> str:
        return "langfuse" if self._lf is not None else "local"

    def start(self, method: str, sha8: str, args_summary: str) -> TraceSpan:
        return TraceSpan(method, sha8, args_summary, self.effective)

    def end(self, span: TraceSpan, result) -> None:
        if self._lf is not None:
            try:
                trace = self._lf.trace(name=f"llm.{span.method}", id=span.sha8)
                trace.generation(
                    name=span.method,
                    input=span.args_summary,
                    output=str(getattr(result, "raw", ""))[:500],
                    metadata={"ok": getattr(result, "ok", False),
                              "degraded": getattr(result, "degraded", False)},
                )
            except Exception:
                # Langfuse instrumentation failure must not affect the main flow; local still keeps a record
                self._local.end(TraceSpan(span.method, span.sha8, span.args_summary, "local"), result)
                return
        self._local.end(span, result)   # local always keeps a copy


def get_trace_handler():
    """Pick by config: LANGFUSE_ENABLED=1 -> LangfuseHandler (falls back to local on failure); otherwise pure local."""
    from .. import config
    if config.LANGFUSE_ENABLED:
        return LangfuseHandler()
    return LocalTraceHandler()
