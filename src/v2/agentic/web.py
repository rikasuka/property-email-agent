"""Optional web-search tool factory (Tavily) for the adaptive route_question branch.

INTENT (why optional and off by default):
    The official adaptive-RAG reference gives route_question a web_search option (for questions the
    local knowledge base can't answer). Our knowledge base is a curated multilingual property/real-
    estate FAQ; web answers are out of scope for the interview prototype, and there is no
    TAVILY_API_KEY in this environment. So the web branch is wired but inert by default:
    build_web_tool() returns None unless BOTH AGENTIC_RAG_WEB_SEARCH=1 AND TAVILY_API_KEY are set.
    When None, node_route_question's stub never picks "web_search" and the web node never appears.

Degradation: any Tavily import/init failure returns None (=> no web branch), never raises.
"""
from __future__ import annotations

import os


def build_web_tool():
    """Return a TavilySearchResults tool, or None when web search is disabled/unavailable.

    None conditions: AGENTIC_RAG_WEB_SEARCH=0, no TAVILY_API_KEY, or langchain_community/Tavily
    import failure. Returning None (not raising) is the contract node_route_question relies on.
    """
    from .. import config
    config.reload()

    if not getattr(config, "AGENTIC_RAG_WEB_SEARCH", 0):
        return None
    if not os.getenv("TAVILY_API_KEY"):
        return None

    # langchain-community moved Tavily across releases; try the known import paths in order.
    TavilySearchResults = None
    for mod_path, attr in (
        ("langchain_community.tools.tavily_search.tool", "TavilySearchResults"),
        ("langchain_community.tools.tavily_search", "TavilySearchResults"),
    ):
        try:
            m = __import__(mod_path, fromlist=[attr])
            TavilySearchResults = getattr(m, attr)
            break
        except Exception:  # noqa: BLE001
            continue
    if TavilySearchResults is None:
        return None
    try:
        return TavilySearchResults(max_results=3)
    except Exception:  # noqa: BLE001 - any init failure -> no web branch
        return None
