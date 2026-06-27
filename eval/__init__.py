"""eval package — eval-driven development

Maps to:
- Requirements revision & supplements §A "Evaluation & Testing" (🔴 must add)
- Requirements revision & supplements §11 Acceptance criteria "quantified acceptance"
- Andrew Ng's "Agentic AI": "Eval-driven development is key to Agentic AI"

Entry points:
    python -m eval.run                  # run the full evaluation, output a markdown report + JSONL details
    python -m eval.run --help           # see all arguments
    python -m eval.run --limit 5        # run only the first 5 cases (smoke test before demo)
    python -m eval.run --no-ragas        # skip the RAG triplet (degrade when no OpenAI key)
    python -m eval.run --out custom.md   # specify the report path

Evaluation dimensions (each has a "satisfaction line", see eval.metrics.NOTES / report notes column):
1. Classification accuracy + confusion matrix (sklearn)
2. Language detection accuracy
3. Risk check precision / recall / F1 (High = positive; demo High interceptions must not be missed)
4. RAG triplet (RAGAS: faithfulness / answer_relevancy / context_precision, LLM-as-judge)

Data contract:
- Reads data/test/emails.jsonl, one TestEmail per line (see data/schema.py)
- Calls the LangGraph graph: from src.graph import build_graph; g = build_graph(); g.invoke(initial_state)
- The graph must produce a final state conforming to eval.state.ExpectedGraphState
"""

from __future__ import annotations

__version__ = "0.1.0"

# Import submodules inside functions to avoid a hard dependency on RAGAS/sklearn when running `python -m eval.run --help`.
