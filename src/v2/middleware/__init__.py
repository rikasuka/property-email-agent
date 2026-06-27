"""v2 middleware package: a responsibility chain wrapped around LLMProvider.

Current implementation (filled in incrementally across v2 phases):
    base.py            -- MiddlewareProvider + Middleware Protocol (P0-1)
    pii.py             -- A5 PII redaction layer (P0-2)
    spotlighting.py    -- A8 Spotlighting DataMarking (P1-8)
    trace.py           -- A4 Langfuse trace + prompt_sha8 (P0-3)
    router.py          -- A13 small/large routing + prefix cache (P2)
"""
