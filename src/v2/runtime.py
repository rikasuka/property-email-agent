"""v2 programmatic entry facade: engage middleware + recall/persist thread memory + run the v2 graph.

Why this layer exists separately (corresponds to "decoupling" + giving A12 a [real] caller):
    - engage_v2() is invoked once centrally here, so callers (eval/scripts/standalone end-to-end)
      need not care about middleware rebinding details.
    - A12 thread_store's recall_thread_memory / capture_thread_memory are [actually invoked] here
      -- previously dead code (zero runtime callers); this facade closes the loop
      recall→(inject into observable timeline)→invoke→capture, turning A12 from "has API but no
      caller" into "alive at runtime".
    - recall goes into the timeline [observable], not into the draft (v1 node_generate signature is
      fixed with no memory param and v1 is immutable; reaching the draft = A12 future work, needs a
      v2 generate node) -- honest boundary, see thread_store.py docstring.

Division of labor with the UI:
    UI (app.py) goes through init_graph's UI_GRAPH switch + its own HITL interrupt/resume flow
    (interrupt→get_state→Command resume), bypassing this function. This function serves
    eval/scripts/standalone end-to-end (using build_graph_v2, node_auto_approve auto-passes,
    running straight to END).
"""
from __future__ import annotations

from . import config, engage_v2


def run_email_v2(email_text: str, email_id: str, thread_id: str = "demo",
                 resume_value=None) -> dict:
    """v2 end-to-end for one email: engage → recall → invoke → capture → return state.

    - V2_ENABLED=0 → engage_v2 does not rebind (= v1 nodes use the bare provider); graph is still
      build_graph_v2 (with GRADE_MODE=disabled behaves = v1, only adds a noop grade node).
    - MEMORY_THREAD=off → recall/capture are no-ops (= v1 has no memory); on → recall injects into
      the timeline, capture after running (category/last_risk/last_reply summary, already
      de-identified).
    - resume_value: reserved (non-HITL graph currently auto_approve, no interrupt); signature
      aligns with v1 run_email.
    """
    config.reload()
    engage_v2()                                          # middleware overrides unchanged v1 nodes

    # Graph selection: AGENTIC_RAG=adaptive -> the full Adaptive Agentic RAG graph (3 corrective
    # cycles); otherwise the current build_graph_v2 (off path, bit-for-bit unchanged). The adaptive
    # graph's 3 cycles need more headroom than v1's linear pipeline, so it is invoked with
    # adaptive_recursion_limit() (derived from MAX_ITERS); the iteration caps in conditionals.py are
    # the real termination guard.
    adaptive = str(config.AGENTIC_RAG).lower() == "adaptive"
    if adaptive:
        from .agentic.adaptive import build_graph_v2_adaptive, adaptive_recursion_limit
        graph = build_graph_v2_adaptive()
        recursion_limit = adaptive_recursion_limit()      # derived from MAX_ITERS -> no RecursionError
    else:
        from .graph import build_graph_v2
        graph = build_graph_v2()                         # non-HITL: auto_approve falls back to END
        recursion_limit = 25                             # v2 linear pipeline, default headroom

    recall: dict[str, str] = {}
    if config.MEMORY_THREAD:
        from .memory.thread_store import (recall_thread_memory,
                                          memory_timeline_note)
        recall = recall_thread_memory(thread_id)

    timeline_seed = []
    note = memory_timeline_note(recall) if recall else None
    if note:
        timeline_seed.append(note)                       # recall into timeline (observable)

    state = graph.invoke({"email_text": email_text, "email_id": email_id,
                          "timeline": timeline_seed, "degraded": False},
                         config={"recursion_limit": recursion_limit})

    if config.MEMORY_THREAD:
        from .memory.thread_store import capture_thread_memory
        capture_thread_memory(thread_id, state)
    return state
