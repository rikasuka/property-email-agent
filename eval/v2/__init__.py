"""v2 eval track package: A3 pass^k / A2 injected ASR / A10 nDCG / A1-A11 A/B.

Each track is independent and can run standalone; EVAL_TRACKS env selects tracks;
EVAL_MODE=mock/llm toggles real vs stub.
This package only handles registration and dispatch; implementations live in each track module.
"""
