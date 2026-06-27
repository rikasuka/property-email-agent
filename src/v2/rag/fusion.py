"""A11 fusion strategy interface + two implementations: max_norm (v1) / rrf (A11).

Addresses v1's pain point: fusion was hard-coded as [normalized max-fusion] (not RRF) and
non-swappable. A11 lifts fusion into a strategy, with max_norm / rrf coexisting; env switching
+ A/B dual-run (measured by nDCG) decides whether to switch — if RRF is unstable, keep max_norm
(honestly marked, not blindly switched).

Interface: fusion(vector_scores, bm25_scores) -> {doc_idx: fused score [0,1]}.
Both legs receive {idx: raw score}: the vector leg is cosine ([0,1]), the BM25 leg is raw BM25 score.
- MaxNormFusion: v1 behavior — raw vector value + BM25 normalized-by-max *0.9, take max per idx.
- RRFusion: reciprocal rank fusion 1/(K+rank), sum both legs, then normalize to [0,1] (divide by
  the theoretical upper bound 2/(K+1)) — otherwise RRF scores ~0.03 would all be filtered out by
  SIM_THRESHOLD=0.35, RRF would always be empty, and A/B comparison would be impossible.
"""
from __future__ import annotations

from typing import Protocol

_RRF_K = 60  # Standard RRF constant


class FusionStrategy(Protocol):
    name: str

    def fuse(self, vector_scores: dict[int, float],
             bm25_scores: dict[int, float]) -> dict[int, float]: ...


class MaxNormFusion:
    """v1's normalized max-fusion. Take the max of vector (cosine) and BM25 (normalized *0.9) per idx."""

    name = "max_norm"

    def fuse(self, vector_scores: dict[int, float], bm25_scores: dict[int, float]) -> dict[int, float]:
        out = dict(vector_scores)                       # Vector leg cosine already in [0,1]
        if not bm25_scores:
            return out
        max_bm = max(bm25_scores.values()) or 1.0
        for idx, s in bm25_scores.items():
            norm = min(s / max_bm, 1.0) * 0.9           # BM25 weight slightly lower than vector
            out[idx] = max(out.get(idx, 0.0), norm)
        return out


class RRFusion:
    """Reciprocal Rank Fusion. Each leg scored by rank as 1/(K+rank), summed then normalized to [0,1]."""

    name = "rrf"

    def fuse(self, vector_scores: dict[int, float], bm25_scores: dict[int, float]) -> dict[int, float]:
        def _rrf(scores: dict[int, float]) -> dict[int, float]:
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return {idx: 1.0 / (_RRF_K + rank + 1) for rank, (idx, _) in enumerate(ranked)}

        out: dict[int, float] = {}
        for idx, s in _rrf(vector_scores).items():
            out[idx] = out.get(idx, 0.0) + s
        for idx, s in _rrf(bm25_scores).items():
            out[idx] = out.get(idx, 0.0) + s
        # Normalize to [0,1]: theoretical max = both legs rank 1 = 2/(K+1)
        ceil = 2.0 / (_RRF_K + 1)
        if ceil > 0:
            out = {idx: min(s / ceil, 1.0) for idx, s in out.items()}
        return out


_FACTORIES = {"max_norm": MaxNormFusion, "rrf": RRFusion}


def get_fusion(which: str | None = None) -> FusionStrategy:
    """Select per RAG_FUSION; unknown name -> max_norm (always registered fallback)."""
    from .. import config
    config.reload()
    name = (which or config.RAG_FUSION or "max_norm").strip().lower()
    return (_FACTORIES.get(name) or MaxNormFusion)()
