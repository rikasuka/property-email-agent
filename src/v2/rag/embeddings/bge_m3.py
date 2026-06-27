"""BGEM3Embedding: A1 true multilingual embedding (BAAI/bge-m3).

Addresses v1 structural weakness: all-MiniLM-L6-v2 is English-centric, relying on
BM25 for zh/ja/ko. BGE-M3 is a genuinely multilingual dense+sparse model with
significantly better multilingual recall than MiniLM. This class is a real code
path: import FlagEmbedding, load the model, encode to get dense_vecs.

Degradation: FlagEmbedding not installed (~2.3GB, unlikely on demo machines) /
no GPU / model download failure -> __init__ try/except sets available=False and
does NOT raise. The registry sees available=False and automatically falls back to
V1ChromaEmbedding. So "RAG_EMBEDDING=bge_m3 but the environment lacks it" will not
crash; it degrades honestly to v1 with a logged explanation.

Honesty boundaries:
- This class only takes dense_vecs (used for cosine); BGE-M3's sparse tower
  (colbert/multivec) is considered only after A/B verifying the multilingual gain
  (see A11) - not added until proven stable.
- Switching to BGE-M3 for real requires an A/B test (eval/v2/rag_ab), not a blind
  switch on "multilingual models must be better" - this is the honesty red line.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("v2.rag.bge_m3")


class BGEM3Embedding:
    name = "bge_m3"

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model = None
        self.available = False
        self.dim = 0
        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore  # ~2.3GB, optional heavy dependency
            self._model = BGEM3FlagModel(model_name, use_fp16=True)
            probe = self._model.encode(["ping"], return_dense=True, return_sparse=False,
                                       return_colbert_vecs=False)
            self.dim = int(probe["dense_vecs"].shape[1])
            self.available = True
            logger.info("BGE-M3 就绪(dim=%d)", self.dim)
        except Exception as e:                    # noqa: BLE001 - not installed / no GPU / download failure -> degrade
            logger.info("BGE-M3 不可用(%s: %s)——注册表将降级 v1_chroma",
                        type(e).__name__, str(e)[:120])

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.available or not texts:
            return []
        try:
            out = self._model.encode(list(texts), return_dense=True,
                                     return_sparse=False, return_colbert_vecs=False)
            vecs = out["dense_vecs"]
            return [[float(x) for x in row] for row in vecs]
        except Exception as e:                    # noqa: BLE001
            logger.warning("BGE-M3 embed 失败(%s)", type(e).__name__)
            return []
