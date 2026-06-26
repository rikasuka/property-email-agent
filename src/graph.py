"""Backward-compatibility layer for the graph entry point.

History: this was once a temporary stub (mocking the graph contract for the
evaluation pipeline to validate against). The real graph now lives in
src/workflow.py. This file only re-exports it so that
`from src.graph import build_graph` keeps working (the eval/runner.py contract).

build_graph() returns an "evaluation-friendly" graph: no HITL interrupt,
auto-approve, and state flattened to the evaluation contract fields.
For a graph with real human approval (for the UI), use
src.workflow.build_graph_hitl().
"""

from .workflow import build_graph  # Evaluator entry point: auto-approve + flatten state

__all__ = ["build_graph"]
