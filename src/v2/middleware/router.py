"""A13 model routing + prefix caching (conditional item / P2).

Targeting: all v1 LLM calls go through the same provider and the same model — light tasks
(detect_language/classify/translate) and heavy tasks (generate_draft/risk_check) share one tier,
which is both expensive and slow. A13 does two things:
  ① Route by method to one of two tiers, small / large (configurable via MODEL_SMALL / MODEL_LARGE, not hard-coded);
  ② Add a prefix cache for the DeepSeek-compatible endpoint (repeated system-prompt hits on cached_tokens cut cost/latency).

═══════════════════════════════════════════════════════════════════════════════
[Honest boundary (P2, must be stated clearly)]
  - Routing is a [configurable strategy]; by default MODEL_ROUTER=off -> no router is added to the chain,
    and the v1 provider is passed through (= v1 single tier).
  - Routing [taking effect] requires a [routing-aware provider] (one that reads ctx["model_tier"] to pick the model) —
    the v1 provider is unmodifiable and does not read ctx, so the router is currently [observable only in traces]
    (it stamps tier/model into ctx so the trace can see the decision); actually switching the model by tier is a
    long-term provider extension. P2 does not pretend "tier switching has already cut cost".
  - prefix caching [is not a flip-and-it-works switch]: whether a DeepSeek/OpenAI-compatible endpoint really returns
    cached_tokens must be [verified at deploy time with a real curl probe] (probe_prefix_cache); if it returns none,
    set PREFIX_CACHE=off. With no key / no network on this machine it cannot be verified, so it defaults to off —
    deliberately conservative, not pretending "already cached".
═══════════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .. import config
from .base import Middleware  # noqa: F401  (for types/docs)

# Light -> small tier; heavy -> large tier. Others (unknown methods) conservatively fall to large.
_SMALL_METHODS = {"detect_language", "classify", "translate"}
_LARGE_METHODS = {"generate_draft", "risk_check"}


def route(method: str) -> str:
    """Method -> tier. Light tasks -> small, heavy tasks -> large, unknown conservatively -> large."""
    if method in _SMALL_METHODS:
        return "small"
    return "large"                                    # large_methods ∪ unknown


def _model_for(tier: str) -> str:
    return os.getenv("MODEL_LARGE", "large") if tier == "large" else os.getenv("MODEL_SMALL", "small")


class ModelRouterMiddleware:
    """A13 routing middleware: stamps tier/model into ctx (args unchanged; routing is a side-channel).

    Precondition to take effect: a routing-aware provider reads ctx["model_tier"]. The v1 provider does not -> currently observable only in traces.
    """

    name = "router"

    def mask(self, method: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, dict]:
        tier = route(method)
        return args, kwargs, {"model_tier": tier, "model": _model_for(tier), "method": method}

    def unmask(self, method: str, result, ctx: dict):
        return result                                 # routing does not modify the result


def get_router_middleware():
    """MODEL_ROUTER=on -> returns ModelRouterMiddleware; off -> None (not added to the chain, = v1)."""
    config.reload()
    if not config.MODEL_ROUTER:
        return None
    return ModelRouterMiddleware()


# --------------------------------------------------------------------------- #
# prefix cache probe (verify cached_tokens via a real curl at deploy time)
# --------------------------------------------------------------------------- #

def _parse_cache_usage(usage: dict) -> dict:
    """Parse cached_tokens out of a usage dict. DeepSeek=prompt_cache_hit_tokens;
    OpenAI=usage.prompt_tokens_details.cached_tokens. Neither present -> supported False."""
    if not isinstance(usage, dict):
        return {"supported": False, "cached_tokens": 0}
    # DeepSeek style
    hit = usage.get("prompt_cache_hit_tokens")
    if isinstance(hit, (int, float)) and hit > 0:
        return {"supported": True, "cached_tokens": int(hit)}
    # OpenAI style
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
        if isinstance(cached, (int, float)) and cached > 0:
            return {"supported": True, "cached_tokens": int(cached)}
    return {"supported": False, "cached_tokens": 0}


def probe_prefix_cache(endpoint: str, api_key: str, prompt: str,
                       model: str = "deepseek-chat", timeout: float = 20.0) -> dict:
    """Send the same prompt to the endpoint twice in a row and check whether the second call returns cached_tokens.

    Returns {supported, cached_tokens, error}. On network/auth failure -> supported False + error, no exception raised.
    [At deploy time] use this to decide PREFIX_CACHE on/off; defaults to off when no key / no network on this machine.
    """
    def _once() -> dict:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": "ping"}],
            "max_tokens": 1,
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint, data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:   # noqa: S310 (deploy tool)
            return json.loads(resp.read().decode("utf-8"))

    try:
        _once()                                       # first call: fills the cache
        second = _once()                              # second call: should hit
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"supported": False, "cached_tokens": 0, "error": f"{type(e).__name__}: {e}"}
    except Exception as e:                            # auth/parsing etc.
        return {"supported": False, "cached_tokens": 0, "error": f"{type(e).__name__}: {e}"}

    parsed = _parse_cache_usage(second.get("usage") or {})
    return {"supported": parsed["supported"], "cached_tokens": parsed["cached_tokens"],
            "error": None}
