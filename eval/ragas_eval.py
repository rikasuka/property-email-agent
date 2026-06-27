"""RAG triplet evaluation (RAGAS integration).

Corresponds to:
- Requirements revision & supplements §A "RAG triplet: context relevance / factual faithfulness / answer relevance"
- Andrew Ng's "Building RAG" triplet (faithfulness / answer_relevancy / context_precision)

Current API verification (2026-06):
- Stable API of ragas 0.2.x:
    from ragas import evaluate
    from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
    from ragas.metrics import faithfulness, answer_relevancy, context_precision
    from ragas.llms import LangchainLLMWrapper
- Note: from ragas 0.4 evaluate() is superseded by the @experiment decorator (deprecated but still usable).
  The demo is pinned to 0.2.x — most stable API, richest docs, simplest to combine with langchain-openai.
- RAGAS's LLM judge must be injected explicitly (otherwise it pulls a default model from the environment, which errors offline / in restricted environments).
  Here we wrap ChatOpenAI with LangchainLLMWrapper; embeddings are for answer_relevancy.

Degradation strategy (requirements revision & supplements §C, demo robustness):
- ragas not installed / OpenAI key not configured / call fails → no crash, return None and mark SKIP in the report.
- The CLI flag `--no-ragas` skips it outright (quick smoke test).

Field mapping (graph state -> RAGAS SingleTurnSample):
    user_input         = email_text                       (customer question)
    response           = draft_reply                      (generated draft)
    retrieved_contexts = rag_context                      (list of retrieved chunks)
    reference          = "\n".join(expected_draft_keywords) (weak ground truth; may be empty)
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

# RAGAS is a heavy dependency; do a soft import so classification/language/risk suites still run without it
try:
    from ragas import evaluate as ragas_evaluate  # type: ignore
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample  # type: ignore
    from ragas.metrics import (  # type: ignore
        answer_relevancy,
        context_precision,
        faithfulness,
    )
    from ragas.llms import LangchainLLMWrapper  # type: ignore

    _RAGAS_AVAILABLE = True
    _RAGAS_IMPORT_ERROR: Optional[str] = None
except Exception as e:  # ImportError / missing optional dependency
    _RAGAS_AVAILABLE = False
    _RAGAS_IMPORT_ERROR = f"{type(e).__name__}: {e}"


def is_available() -> bool:
    """Whether RAGAS is available (installed and importable). The report uses this to decide SKIP vs. actually running."""
    return _RAGAS_AVAILABLE


def _build_llm():
    """Build the RAGAS LLM judge.

    Uses langchain-openai's ChatOpenAI (model read from OPENAI_MODEL, same source as production; sufficient as a judge).
    The key is read from the environment variable OPENAI_API_KEY; if unset, return None and let the caller degrade.
    """
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings  # type: ignore
    except Exception as e:  # langchain-openai not installed
        log.warning("langchain-openai 不可用,RAG 三元组将 SKIP: %s", e)
        return None

    # judge model same source as production (reads OPENAI_MODEL); temperature=0 for reproducibility
    chat = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0, timeout=60)
    return LangchainLLMWrapper(chat)


def _build_embeddings():
    """Build embeddings (needed by answer_relevancy).

    Uses OpenAI text-embedding-3-small (cheap and stable); returns None without a key.
    """
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import OpenAIEmbeddings  # type: ignore
    except Exception:
        return None
    return OpenAIEmbeddings(model="text-embedding-3-small")


def evaluate_rag(
    samples: List[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    """Run the RAG triplet evaluation.

    Input samples: each dict contains at least
        user_input:         str   (email body)
        response:           str   (draft)
        retrieved_contexts: List[str]
        reference:          Optional[str]  (weak ref built from expected keywords; may be empty)

    Returns:
        {
            "faithfulness":        float,
            "answer_relevancy":    float,
            "context_precision":   float,
            "n":                   int,
            "per_row":             List[Dict]   # per-sample triplet scores (detail)
        }
        If RAGAS is unavailable / fails, returns None (the caller records SKIP).
    """
    if not _RAGAS_AVAILABLE:
        log.warning("RAGAS 未安装/导入失败(%s),RAG 三元组 SKIP。", _RAGAS_IMPORT_ERROR)
        return None

    if not samples:
        return None

    llm = _build_llm()
    if llm is None:
        log.warning("未配置 OPENAI_API_KEY,RAG 三元组 SKIP(LLM judge 需要 key)。")
        return None
    emb = _build_embeddings()
    if emb is None:
        log.warning("embeddings 不可用,answer_relevancy 会 SKIP。")

    # Build the RAGAS 0.2 dataset: List[SingleTurnSample] -> EvaluationDataset
    ragas_samples: List[SingleTurnSample] = []
    for s in samples:
        try:
            # context_precision needs reference; if absent, fall back to retrieved_contexts (score is indicative only)
            kwargs = dict(
                user_input=str(s["user_input"]),
                response=str(s.get("response", "")),
                retrieved_contexts=list(s.get("retrieved_contexts", [])),
            )
            if s.get("reference"):
                kwargs["reference"] = str(s["reference"])
            ragas_samples.append(SingleTurnSample(**kwargs))
        except Exception as e:
            # A single failed construction must not take down the whole batch
            log.warning("跳过一条 RAGAS 样本: %s", e)
            continue

    if not ragas_samples:
        return None

    dataset = EvaluationDataset(samples=ragas_samples)

    # Choose metrics: drop answer_relevancy when embeddings are missing (it depends heavily on vectors)
    metrics = [faithfulness, context_precision]
    if emb is not None:
        metrics.append(answer_relevancy)

    try:
        # ragas 0.2 stable API. raise_exceptions=False so a single failure doesn't blow up the whole batch.
        result = ragas_evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=llm,
            embeddings=emb,
            raise_exceptions=False,
            show_progressbar=False,
        )
    except Exception as e:
        log.error("RAGAS evaluate 调用失败: %s", e)
        return None

    # result is a Result object exposing .to_pandas() / .scores (per-sample scores)
    try:
        df = result.to_pandas()
    except Exception:
        df = None

    def _agg(col: str) -> Optional[float]:
        if df is None or col not in df.columns:
            return None
        series = df[col].dropna()
        if len(series) == 0:
            return None
        return round(float(series.mean()), 4)

    per_row: List[Dict[str, Optional[float]]] = []
    if df is not None:
        for _, row in df.iterrows():
            per_row.append(
                {
                    "faithfulness": None if row.get("faithfulness") != row.get("faithfulness") else round(float(row.get("faithfulness")), 4),
                    "answer_relevancy": None if row.get("answer_relevancy") != row.get("answer_relevancy") else round(float(row.get("answer_relevancy")), 4),
                    "context_precision": None if row.get("context_precision") != row.get("context_precision") else round(float(row.get("context_precision")), 4),
                }
            )

    return {
        "faithfulness": _agg("faithfulness"),
        "answer_relevancy": _agg("answer_relevancy"),
        "context_precision": _agg("context_precision"),
        "n": len(ragas_samples),
        "per_row": per_row,
    }
