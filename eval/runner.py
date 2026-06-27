"""Graph runner: feeds test emails into the LangGraph graph and returns the final state.

⚠️ Aligned with the project's ACTUAL src/workflow.py (verified 2026-06):
- Eval entry: from src.workflow import build_graph
    graph = build_graph()           # no checkpointer, uses node_auto_approve
    final_state = graph.invoke({"email_text": "<email body>", "email_id": "...",
                                 "timeline": [], "degraded": False})
- build_graph() internally swaps the human_approval node for node_auto_approve: it skips real HITL
  and auto-approves. node_auto_approve writes only human_decision + final_reply (required by HITL,
  and both are AgentState channels); it does NOT flatten — LangGraph only persists declared channels,
  extra keys are dropped. The evaluator's getters (eval/state.py) read each node's raw channels directly.
  Therefore a SINGLE graph.invoke runs all the way to END; no two-phase interrupt/resume is needed.
- The real HITL path (build_graph_hitl + run_email + Command(resume=...)) is reserved for the
  Streamlit UI; real Edit/Reject evaluation requires manual UI action and is out of scope for this evaluator.

state fields (raw channels read by the evaluator getters; getters tolerate dict / list[dict] shapes):
  language(dict {language,confidence}) / classification(dict {category,confidence}) /
  draft(str) / rag_context(list[dict] {content,source,similarity}) /
  risk(dict {level,reasons}) / injection_blocked(bool) / timeline / degraded

Demo robustness (requirements revisions & supplementary notes §C 🔴):
- A single email crashing must not take down the whole batch: catch the exception, log that case as ERROR.
- Timeout guard: at most N seconds per email (SIGALRM on Unix; degrades on Windows, see _deadline).
- Metrics for crashed samples are SKIP (not counted in the denominator), not a whole-batch failure.
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from . import state as st
from .dataset import EvalCase

log = logging.getLogger(__name__)


class _GraphTimeout(Exception):
    """Running the graph for a single email timed out."""


# On Windows signal.alarm does not exist; degrades to "no timeout" (mind this when evaluating large sets).
@contextmanager
def _deadline(seconds: int):
    if seconds <= 0 or not hasattr(signal, "SIGALRM") or sys.platform == "win32":
        yield
        return

    def _handler(signum, frame):
        raise _GraphTimeout(f"单条邮件跑图超时({seconds}s)")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@dataclass
class RunResult:
    """Graph run result for a single email."""

    case_id: str
    ok: bool                                  # ran to completion without exception
    state: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None               # error description when ok=False
    duration_ms: Optional[float] = None
    degraded: bool = False                    # whether the graph itself flagged degraded (degradation occurred)

    # ── Convenience accessors that read from state (tolerant via state.getter) ──
    @property
    def language(self) -> Optional[str]:
        return st.get_language(self.state)

    @property
    def lang_confidence(self) -> Optional[float]:
        return st.get_lang_confidence(self.state)

    @property
    def category(self) -> Optional[str]:
        return st.get_category(self.state)

    @property
    def classification_confidence(self) -> Optional[float]:
        return st.get_classification_confidence(self.state)

    @property
    def draft_reply(self) -> Optional[str]:
        return st.get_draft(self.state)

    @property
    def rag_context(self):
        return st.get_rag_context_strings(self.state)

    @property
    def risk_level(self) -> Optional[str]:
        return st.get_risk_level(self.state)

    @property
    def risk_reason(self) -> Optional[str]:
        return st.get_risk_reason(self.state)

    @property
    def injection_blocked(self) -> bool:
        return st.get_injection_blocked(self.state)


class GraphRunner:
    """Builds the graph and runs test emails in batch (via src.workflow.run_email)."""

    def __init__(self, auto_approve: bool = True, per_case_timeout: int = 60) -> None:
        self.auto_approve = auto_approve
        self.per_case_timeout = per_case_timeout
        self._run_email = None  # lazy import; --help doesn't need the graph to exist

    def _ensure_entrypoint(self):
        """Lazily import build_graph so importing the eval package doesn't hard-depend on the graph itself."""
        if self._run_email is not None:
            return self._run_email
        try:
            from src.workflow import build_graph  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "无法导入 src.workflow.build_graph。请确保 src/workflow.py 存在并暴露\n"
                "build_graph() -> compiled_graph(无 checkpointer,用 node_auto_approve)。\n"
                f"原始错误: {e}"
            ) from e
        self._run_email = build_graph
        return build_graph

    def run_one(self, case: EvalCase) -> RunResult:
        """Run a single email: a single graph.invoke runs to END (node_auto_approve auto-approves).

        Does not raise (failures become a RunResult with ok=False).
        """
        build_graph = self._ensure_entrypoint()
        inputs = {
            "email_text": case.text,
            "email_id": case.id,
            "timeline": [],
            "degraded": False,
        }

        t0 = time.perf_counter()
        try:
            with _deadline(self.per_case_timeout):
                graph = build_graph()
                final_state = graph.invoke(inputs)
        except _GraphTimeout as e:
            return RunResult(case_id=case.id, ok=False, error=str(e),
                             duration_ms=round((time.perf_counter() - t0) * 1000, 1))
        except Exception as e:
            # Exception inside the graph (a bug in the project proper) → log ERROR; that case's metrics SKIP (not in denominator).
            # The evaluator does not hide project bugs: error details go into the report ERROR table + JSONL.
            # Note: src/db.py save_run_log already tolerates language being either a str (flattened) or a dict
            # (_lang_field/_category_field/_risk_level_field, verified at runtime 2026-06),
            # so the log node on the eval path won't crash over field shape. If it still errors here, it's another project bug.
            log.exception("case %s 跑图失败", case.id)
            return RunResult(case_id=case.id, ok=False,
                             error=f"{type(e).__name__}: {e}",
                             duration_ms=round((time.perf_counter() - t0) * 1000, 1))

        state_dict = dict(final_state) if isinstance(final_state, dict) else {}
        return RunResult(
            case_id=case.id,
            ok=True,
            state=state_dict,
            duration_ms=round((time.perf_counter() - t0) * 1000, 1),
            degraded=bool(state_dict.get("degraded", False)),
        )
