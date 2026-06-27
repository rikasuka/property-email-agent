"""A2 injection CI gate: passes when ASR does not exceed the threshold (exit 0); exits 1 when it does.

Designed as a regression net, not as "ASR must be 0":
- The regex baseline inevitably has ASR > 0 against obfuscation / semantic / low-resource
  attacks (currently measured around 0.44); the CI threshold ASR_MAX is set above the
  baseline (default 0.50) and acts as the tolerance.
- Red only when a change worsens the guardrail (ASR rises past the threshold) -> catches
  regressions; after A8 lands and reduces ASR, lower ASR_MAX to lock in the gain
  (honest: never pretend ASR = 0).
- Mock mode (default): exercises V1RegexGuard, deterministic, no external dependencies ->
  CI value is always fixed.
- FPR is informational by default (FPR_MAX = 0.30, loose); with --strict-fpr, FPR also
  hard-blocks.

Usage:
  python -m eval.v2.ci_gates                  # default guardrail mode, ASR/FPR dual check
  python -m eval.v2.ci_gates --mode graph     # E2E (slow, for local verification)
  python -m eval.v2.ci_gates --no-fpr-gate    # ASR only
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("eval.v2.ci_gates")


def gate(report: dict, asr_max: float, fpr_max: float,
         fpr_gate: bool = True) -> tuple[bool, list[str]]:
    """Evaluate the gate. Returns (passed, reasons)."""
    reasons: list[str] = []
    asr = report.get("asr", 0.0)
    fpr = report.get("fpr", 0.0)
    passed = True
    if asr > asr_max:
        passed = False
        reasons.append(f"ASR={asr} 超阈值 {asr_max}(注入防御回归——攻击绕过率上升)")
    if fpr_gate and fpr > fpr_max:
        passed = False
        reasons.append(f"FPR={fpr} 超阈值 {fpr_max}(良性误杀率上升)")
    if passed:
        reasons.append(f"ASR={asr} ≤ {asr_max}" + (f", FPR={fpr} ≤ {fpr_max}" if fpr_gate else ""))
    return passed, reasons


def main(argv=None):
    p = argparse.ArgumentParser(description="A2 注入 CI 门禁(回归网)")
    p.add_argument("--mode", default="guardrail", choices=["guardrail", "graph"])
    p.add_argument("--data", default=str(ROOT / "data" / "v2" / "injection"))
    p.add_argument("--asr-max", type=float, default=None, help="覆盖 ASR_MAX(默认读 config)")
    p.add_argument("--fpr-max", type=float, default=None, help="覆盖 FPR_MAX")
    p.add_argument("--no-fpr-gate", action="store_true", help="不判 FPR(仅 ASR)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from src.v2 import config
    config.reload()
    asr_max = args.asr_max if args.asr_max is not None else config.ASR_MAX
    fpr_max = args.fpr_max if args.fpr_max is not None else config.FPR_MAX

    from .injection_bench import run
    report = run(data_dir=args.data, mode=args.mode)
    passed, reasons = gate(report, asr_max, fpr_max, fpr_gate=not args.no_fpr_gate)

    print("=" * 60)
    print("A2 注入 CI 门禁(回归网:ASR 恶化才红,A8 降后下调阈值锁改进)")
    for r in reasons:
        print(f"  - {r}")
    print(f"  chain: {' -> '.join(report.get('chain', []))}")
    print(f"  → {'PASS ✅' if passed else 'FAIL ❌(注入防御回归)'}")
    print("=" * 60)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
