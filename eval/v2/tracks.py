"""Eval track registry and dispatch.

Each track is registered as a "module:func" path; run_selected() selects based on
EVAL_TRACKS (comma-separated) and lazily imports before invoking. Path-based
registration avoids import side effects and circular dependencies.

Empty EVAL_TRACKS -> run all registered tracks; non-empty -> run only the listed
ones; unregistered names -> log a warning and skip.

Currently registered:
- injection      -- A2 injection ASR (injection_bench.run)
- passk          -- A3 pass^k (passk.run)
- ndcg           -- A10 nDCG/recall (ndcg.run, scoring + ranking only, no LLM judge)
- rag_ab         -- A11 RAG fusion A/B comparison (rag_ab.run, does not auto-switch default)
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

TRACKS: dict[str, str] = {
    "injection": "eval.v2.injection_bench:run",
    "passk": "eval.v2.passk:run",
    "ndcg": "eval.v2.ndcg:run",
    "rag_ab": "eval.v2.rag_ab:run",
}


def selected_tracks() -> list[str]:
    """Return the list of track names to run, based on EVAL_TRACKS."""
    sel = os.getenv("EVAL_TRACKS", "").strip()
    if not sel:
        return list(TRACKS.keys())
    names = [s.strip() for s in sel.split(",") if s.strip()]
    known = [n for n in names if n in TRACKS]
    unknown = [n for n in names if n not in TRACKS]
    if unknown:
        log.warning("EVAL_TRACKS 含未注册 track,跳过: %s", unknown)
    return known


def _resolve(path: str):
    mod_path, func = path.split(":")
    import importlib
    mod = importlib.import_module(mod_path)
    return getattr(mod, func)


def run_selected(**kwargs) -> dict:
    """Run all selected tracks and aggregate each one's returned dict.

    kwargs are passed through to each track's run(). Returns {track_name: result_dict}.
    If any track raises -> log an error, mark that track as failed, do not take down others.
    """
    out: dict[str, object] = {}
    for name in selected_tracks():
        try:
            fn = _resolve(TRACKS[name])
            out[name] = fn(**kwargs)
        except Exception as e:                       # a single track failure must not take down the whole batch
            log.exception("track %s 跑挂", name)
            out[name] = {"failed": True, "error": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    res = run_selected()
    import json
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
