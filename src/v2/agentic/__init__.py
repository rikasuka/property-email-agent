"""Adaptive Agentic RAG package (overrides EVOLUTION_v2.md §A6).

This package implements a full Adaptive RAG using the LangGraph official adaptive-RAG reference
topology (route_question -> retrieve -> grade relevance -> {generate | rewrite+re-retrieve};
generate -> hallucination grade -> {answer grade | regenerate}; answer grade ->
{translate | rewrite+re-retrieve}), instead of hand-rolling the loop.

Design intent (why a whole package):
    - Adopt a real open-source reference rather than reinventing the agentic-RAG wheel
      (user direction: "可以参考和使用开源项目，没必要一开始造 agenticrag 的轮子").
    - Reuse v1 node atoms (injection_guard/language/classify/translate/risk/approval/log) so v1
      source is untouched; only the route->rag->grade->generate segment is replaced by the adaptive
      segment when AGENTIC_RAG=adaptive.
    - Honest degradation: with no API key, every grader falls back to a deterministic stub, so tests
      and eval stay green and the Windows-timeout worry that motivated §A6's cut is structurally
      eliminated (no key -> no HTTP -> no timeout).

Module map:
    retriever.py   - V2Retriever (LangChain BaseRetriever wrapping retrieve_v2) + node_retrieve_v2
    llm.py         - build_chat_model() (mirrors llm_provider OpenAI client) + grader pydantic models
    web.py         - build_web_tool() (Tavily, optional)
    nodes.py       - the adaptive nodes (route/grade/rewrite/generate/hallucination/answer)
    conditionals.py - the 3 cycle routers
    adaptive.py    - build_graph_v2_adaptive() graph builder

Governance boundary (must-read, written into each grader):
    The LangChain ChatModel graders call ChatOpenAI directly — they are NOT one of the 5
    LLMProvider Protocol methods, so they are NOT auto-wrapped by the engage_v2 middleware chain
    (PII->Spotlighting->Trace). Each grader therefore manually masks its inputs when PII_MASK!="off".
    Spotlighting (a structural prompt-layer defense) is intentionally NOT applied to grader prompts —
    an honest gap documented here, not hidden.
"""
