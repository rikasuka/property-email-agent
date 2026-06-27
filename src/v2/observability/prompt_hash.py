"""prompt_sha8: prompt fingerprint (reproducibility).

Targets a v1 pain point: with no trace, the same "derailment" could not be
reproduced or pinpointed to a specific run or the prompt it used. Stamps every
prompt sent to the LLM with an 8-digit sha256 fingerprint and records it in the
trace, so afterward we can correlate and reproduce "which run used which prompt".
"""
from __future__ import annotations

import hashlib


def prompt_sha8(*parts) -> str:
    """Join the given prompt fragments into a canonical string and return the first 8 hex digits of its sha256. None fragments are skipped."""
    canonical = "\n".join(str(p) for p in parts if p is not None)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
