"""Build-time model prefetch. Runs inside the Docker image build (a dedicated RUN layer
BEFORE the business code is COPYed in) so the runtime (HF_HUB_OFFLINE=1) finds every heavy
model already on disk, with NO first-run download and NO network dependency at demo time.

This is the "full image" choice (DECISION: user-approved): the image is larger (~4GB) but
boots into real BGE reranking out of the box — the trade-off matches the Japanese-client
hand-over habit of "one delivery, zero on-site waiting".

Three models, two failure policies:
  1. BAAI/bge-reranker-v2-m3 (~2.2GB, sentence_transformers.CrossEncoder) — the DEFAULT reranker
     (RAG_RERANKER=bge). MUST succeed; a missing reranker silently degrades to passthrough at
     runtime, which would hide a broken prefetch. -> FAIL LOUD (raise, abort the build).
  2. all-MiniLM-L6-v2 ONNX (~200MB) — chromadb 1.5.x's built-in embedding, the DEFAULT vector leg
     (RAG_EMBEDDING=v1). It lives in chromadb's OWN cache (~/.cache/chroma/), NOT under HF_HOME,
     so HF_HUB_OFFLINE does not gate it; if it is not pre-warmed here it downloads lazily on the
     first retrieve despite the offline flag. -> FAIL LOUD.
  3. BAAI/bge-m3 (~2.3GB, FlagEmbedding.BGEM3FlagModel) — the OPT-IN multilingual embedding
     (RAG_EMBEDDING=bge_m3, default is v1). Best-effort: if FlagEmbedding's deps are flaky on the
     build host, warn but do NOT fail — the default path (reranker + v1 embedding) must still ship.

Why a script (not inline RUN python -c): each model load is multi-line and must report clearly
in the build log; centralizing here keeps the Dockerfile readable and the prefetch logic grep-able.
"""
from __future__ import annotations

import sys


def _fetch_bge_reranker() -> None:
    """Default reranker. Mirrors src/v2/rag/reranker.py:101 load (same model, same max_length)."""
    from sentence_transformers import CrossEncoder  # type: ignore

    CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)


def _fetch_chroma_onnx() -> None:
    """chromadb 1.5.x built-in ONNX embedding (all-MiniLM-L6-v2). Triggers download by exercising
    a throwaway PersistentClient: chromadb fetches the ONNX artifact the first time a collection
    needs an embedding function. Uses a temp path so nothing pollutes the real data dir."""
    import chromadb  # type: ignore

    client = chromadb.PersistentClient(path="/tmp/_chroma_prefetch_warmup")
    col = client.get_or_create_collection("prefetch_warmup")
    col.add(documents=["prefetch warmup doc"], ids=["w1"])
    col.query(query_texts=["prefetch"], n_results=1)


def _fetch_bge_m3() -> None:
    """Opt-in multilingual embedding (RAG_EMBEDDING=bge_m3). Best-effort: warn-not-fail.

    Mirrors src/v2/rag/embeddings/bge_m3.py:37. If FlagEmbedding's heavy-dep stack is flaky on the
    build host, the default retrieval path (v1 ONNX embedding) is unaffected, so we ship anyway and
    let the operator re-build with a fixed FlagEmbedding if they need the bge_m3 leg.
    """
    try:
        from FlagEmbedding import BGEM3FlagModel  # type: ignore

        BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    except Exception as exc:  # noqa: BLE001 — best-effort, do not abort the build
        print(
            f"WARN: bge-m3 prefetch skipped ({type(exc).__name__}: {str(exc)[:160]}). "
            "Default retrieval (v1 ONNX embedding + BGE reranker) still ships; "
            "rebuild with a working FlagEmbedding to enable the RAG_EMBEDDING=bge_m3 leg.",
            file=sys.stderr,
        )
        return
    print("OK: bge-m3 (opt-in multilingual embedding)")


def main() -> None:
    # Order: the two MUST-succeed models first, the best-effort one last so a bge-m3 warning
    # never masks a reranker/ONNX hard failure.
    _fetch_bge_reranker()
    print("OK: bge-reranker-v2-m3 (default reranker)")
    _fetch_chroma_onnx()
    print("OK: chromadb ONNX embedding (default vector leg)")
    _fetch_bge_m3()


if __name__ == "__main__":
    main()
