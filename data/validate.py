"""Data validation script (CLI entry point).

Usage:
    python -m data.validate            # validate all 5 types
    python -m data.validate faq         # validate FAQ only
    python -m data.validate faq test    # validate the specified types

Exit codes:
    0 = all entries valid
    1 = invalid entries or missing directories/files (details printed)

Design notes (corresponds to revision notes §8):
- Invalid entries are **reported, not crashed on**: all errors are collected
  and printed at once so the user can fix them in one pass;
- Structural checks are also performed: duplicate IDs, missing required
  directories, zero entries per type, etc.;
- Output is color-coded (PASS/WARN/FAIL) for at-a-glance readability in the
  terminal.
"""

from __future__ import annotations

import sys
from collections import Counter
from typing import Dict, List

from .loader import PROJECT_ROOT, load_all
from .schema import SCHEMA_REGISTRY


# ─────────────────────────────────────────────────────────────
# ANSI color (supported on Windows 10+ terminals; falls back to no color when unsupported)
# ─────────────────────────────────────────────────────────────


class _Color:
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    CYAN = "\033[36m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def _enable_ansi() -> None:
    """Enable ANSI escape codes on Windows."""
    if sys.platform == "win32":
        try:
            # nt module, supported on Windows 10 1511+
            import ctypes

            kernel32 = ctypes.windll.kernel32
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def _c(text: str, color: str) -> str:
    return f"{color}{text}{_Color.RESET}"


# ─────────────────────────────────────────────────────────────
# Structural checks
# ─────────────────────────────────────────────────────────────


def _check_unique_ids(items, type_name: str) -> List[str]:
    """Check whether IDs are unique within a single type. Returns a list of errors."""
    errors: List[str] = []
    ids = [getattr(it, "id", None) for it in items]
    dupes = [i for i, n in Counter(ids).items() if n > 1 and i]
    for d in dupes:
        errors.append(f"[{type_name}] ID 重复: '{d}'")
    return errors


def _check_category_file_consistency(items, type_name: str) -> List[str]:
    """The category/lang fields of FAQ/Cases/Templates should implicitly match the filename.

    Only a soft warning is issued here (the filename is not strictly validated,
    because the loader reads the whole directory together).
    """
    # Reserved: if strict validation such as "Repair.jsonl may only contain Repair entries" is needed, record the filename in _parse_jsonl.
    return []


# ─────────────────────────────────────────────────────────────
# Main flow
# ─────────────────────────────────────────────────────────────


def validate(types: List[str] | None = None) -> int:
    """Validate the specified types (all by default). Returns the exit code."""
    _enable_ansi()
    types = types or list(SCHEMA_REGISTRY.keys())

    print(_c("=" * 60, _Color.CYAN))
    print(_c("  数据校验 — 多语言不动产邮件客服 Agent", _Color.BOLD))
    print(_c(f"  项目根目录: {PROJECT_ROOT}", _Color.CYAN))
    print(_c("=" * 60, _Color.CYAN))

    all_data, all_errors = load_all(return_errors=True)
    total_exit = 0

    for type_name in types:
        if type_name not in SCHEMA_REGISTRY:
            print(_c(f"  [SKIP] 未知类型 '{type_name}'", _Color.YELLOW))
            continue

        items = all_data[type_name]
        errs = list(all_errors[type_name])

        # Structural checks
        errs.extend(_check_unique_ids(items, type_name))

        count = len(items)
        err_count = len(errs)

        # Status flag
        if count == 0:
            status = _c("WARN ", _Color.YELLOW)
            hint = "(该类暂无数据,无法评估)"
            total_exit = max(total_exit, 1)
        elif err_count == 0:
            status = _c("PASS ", _Color.GREEN)
            hint = ""
        else:
            status = _c("FAIL ", _Color.RED)
            hint = f"({err_count} 处错误)"
            total_exit = max(total_exit, 1)

        print(f"  {status} {type_name:<12} {count:>4} 条  {hint}")

        # Print error details for this type
        if errs:
            for e in errs:
                print(f"         - {e}")

    # Summary
    print(_c("-" * 60, _Color.CYAN))
    if total_exit == 0:
        print(_c("  全部通过。", _Color.GREEN))
    else:
        print(_c("  存在问题,请按上述提示修改 data/ 下的 .jsonl 文件。", _Color.YELLOW))
    print(_c("-" * 60, _Color.CYAN))

    return total_exit


def main(argv: List[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    return validate(argv)


if __name__ == "__main__":
    raise SystemExit(main())
