"""P2 / A13 model routing + prefix cache probing.

Invariants:
1. route(): light task -> small, heavy task -> large, unknown conservatively large.
2. ModelRouterMiddleware.mask stamps tier/model into ctx (args unchanged); unmask passes through.
3. get_router_middleware: MODEL_ROUTER=off -> None (=v1); on -> ModelRouterMiddleware.
4. _parse_cache_usage: DeepSeek prompt_cache_hit_tokens / OpenAI cached_tokens / none -> supported.
5. probe_prefix_cache: network/auth failure -> supported False + error, does not raise (defensive).

Honest boundary (P2): routing takes effect only with a routing-aware provider (v1 does not read ctx, so currently only trace is observable);
prefix cache is off by default, only enabled after curl-based verification at deploy time. This test only verifies pure logic + parsing + defensive behavior, and does not send real network requests.
"""
from __future__ import annotations

import pathlib
import sys
from unittest.mock import patch

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.middleware import router as R


# ---------------- route ----------------

def test_route_small_methods():
    assert R.route("detect_language") == "small"
    assert R.route("classify") == "small"
    assert R.route("translate") == "small"


def test_route_large_methods_and_unknown():
    assert R.route("generate_draft") == "large"
    assert R.route("risk_check") == "large"
    assert R.route("unknown_method") == "large"        # unknown conservatively large


# ---------------- ModelRouterMiddleware ----------------

def test_router_mask_stamps_tier_into_ctx():
    mw = R.ModelRouterMiddleware()
    args = ("email text",)
    new_args, kwargs, ctx = mw.mask("classify", args, {})
    assert new_args == args                            # args unchanged (routing is side-channel)
    assert ctx["model_tier"] == "small"
    assert ctx["method"] == "classify"
    assert ctx["model"]                                # has model name


def test_router_mask_large_for_generate():
    mw = R.ModelRouterMiddleware()
    _, _, ctx = mw.mask("generate_draft", ("e", "Repair", [], "ja"), {})
    assert ctx["model_tier"] == "large"


def test_router_unmask_passthrough():
    mw = R.ModelRouterMiddleware()
    sentinel = object()
    assert mw.unmask("classify", sentinel, {"model_tier": "small"}) is sentinel


def test_router_model_from_env(monkeypatch):
    monkeypatch.setenv("MODEL_SMALL", "tiny-1b")
    monkeypatch.setenv("MODEL_LARGE", "big-70b")
    mw = R.ModelRouterMiddleware()
    _, _, ctx_s = mw.mask("classify", ("e",), {})
    _, _, ctx_l = mw.mask("generate_draft", ("e", "Repair", [], "ja"), {})
    assert ctx_s["model"] == "tiny-1b"
    assert ctx_l["model"] == "big-70b"


def test_get_router_middleware_switch(monkeypatch):
    monkeypatch.setenv("MODEL_ROUTER", "0")
    assert R.get_router_middleware() is None           # off -> not attached (=v1)
    monkeypatch.setenv("MODEL_ROUTER", "1")
    assert isinstance(R.get_router_middleware(), R.ModelRouterMiddleware)


# ---------------- _parse_cache_usage ----------------

def test_parse_deepseek_cache_hit():
    out = R._parse_cache_usage({"prompt_cache_hit_tokens": 128, "total_tokens": 200})
    assert out == {"supported": True, "cached_tokens": 128}


def test_parse_openai_cached_tokens():
    out = R._parse_cache_usage({"prompt_tokens_details": {"cached_tokens": 64}})
    assert out["supported"] is True and out["cached_tokens"] == 64


def test_parse_no_cache_returns_unsupported():
    assert R._parse_cache_usage({"total_tokens": 100}) == {"supported": False, "cached_tokens": 0}
    assert R._parse_cache_usage({})["supported"] is False
    assert R._parse_cache_usage(None)["supported"] is False       # non-dict defensive


# ---------------- probe_prefix_cache defensive ----------------

def test_probe_network_error_returns_unsupported(monkeypatch):
    """urlopen raises URLError -> supported False + error, does not propagate up."""
    import urllib.error

    def boom(*a, **kw):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(R.urllib.request, "urlopen", boom)
    out = R.probe_prefix_cache("http://x/v1", "k", "sys prompt")
    assert out["supported"] is False
    assert out["cached_tokens"] == 0
    assert out["error"]                                # has error message


def test_probe_second_call_cache_hit_parses(monkeypatch):
    """Second call returns usage.prompt_cache_hit_tokens -> supported True."""
    calls = {"n": 0}

    class _Resp:
        def __init__(self, usage):
            self._usage = usage

        def read(self):
            import json
            return json.dumps({"usage": self._usage}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return _Resp({"total_tokens": 100})
        return _Resp({"prompt_cache_hit_tokens": 256})

    monkeypatch.setattr(R.urllib.request, "urlopen", fake)
    out = R.probe_prefix_cache("http://x/v1", "k", "sys")
    assert calls["n"] == 2
    assert out["supported"] is True and out["cached_tokens"] == 256


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
