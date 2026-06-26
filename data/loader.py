"""Data loader

Reads and validates from data/<type>/*.jsonl. Invalid entries are **reported
rather than crashed** — all errors are collected and raised at once so the
user (non-developer) can fix everything in one pass.

Usage:
    from data.loader import load_all, load_faq
    faq_items = load_faq()              # read FAQ only
    everything = load_all()             # read all 5 types, returns a dict
    everything, errors = load_all(return_errors=True)  # with error report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Type, TypeVar, Union

from pydantic import BaseModel, ValidationError

from .schema import SCHEMA_REGISTRY

T = TypeVar("T", bound=BaseModel)

# Project root (parent of data/). This file lives at data/loader.py; go up one level.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────
# Single-item / single-file loading
# ─────────────────────────────────────────────────────────────


def _parse_jsonl(path: Path) -> List[dict]:
    """Read a .jsonl file and return a list of raw dicts.

    Blank lines and comment lines (starting with # or //) are skipped.
    A single-line JSON parse failure is recorded as
    {"__parse_error__": ..., "__raw__": ...} and left for the upper-layer
    model validation to report uniformly (ensuring "report, don't crash").
    """
    items: List[dict] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                # tag the source for easier error location
                obj.setdefault("__source__", f"{path.name}:{lineno}")
                items.append(obj)
            else:
                items.append(
                    {
                        "__parse_error__": f"顶层不是 JSON 对象,而是 {type(obj).__name__}",
                        "__source__": f"{path.name}:{lineno}",
                        "__raw__": stripped[:120],
                    }
                )
        except json.JSONDecodeError as e:
            items.append(
                {
                    "__parse_error__": f"JSON 解析失败: {e.msg}",
                    "__source__": f"{path.name}:{lineno}",
                    "__raw__": stripped[:120],
                }
            )
    return items


def _validate_items(
    raw_items: List[dict], model_cls: Type[T]
) -> Tuple[List[T], List[str]]:
    """Validate each raw dict into a Pydantic model.

    Returns (list of valid items, list of error messages). Invalid entries
    are not added to the valid list; their errors are collected.
    """
    valid: List[T] = []
    errors: List[str] = []

    for raw in raw_items:
        source = raw.pop("__source__", "<unknown>")
        parse_err = raw.pop("__parse_error__", None)
        raw.pop("__raw__", None)

        if parse_err:
            errors.append(f"[{source}] {parse_err}")
            continue

        try:
            # exclude_unset=False lets defaults take effect;
            # extra fields (__source__ etc.) have already been popped, so extra=forbid is not triggered
            item = model_cls.model_validate(raw)
            valid.append(item)
        except ValidationError as e:
            # flatten each pydantic error to one line, with source
            for err in e.errors():
                loc = ".".join(str(x) for x in err["loc"])
                errors.append(f"[{source}] 字段 '{loc}': {err['msg']}")
        except Exception as e:  # other surprises (e.g. ValueError from an invalid enum value)
            errors.append(f"[{source}] {type(e).__name__}: {e}")

    return valid, errors


# ─────────────────────────────────────────────────────────────
# Load by type
# ─────────────────────────────────────────────────────────────


def load_type(
    type_name: str,
    project_root: Path | None = None,
    return_errors: bool = False,
) -> Union[List[BaseModel], Tuple[List[BaseModel], List[str]]]:
    """Load a single category of data.

    Args:
        type_name: a key of SCHEMA_REGISTRY, e.g. "faq" / "cases" / "templates" / "rules" / "test"
        project_root: project root directory; None uses the module-level PROJECT_ROOT
        return_errors: if True, returns (items, errors)

    Returns:
        return_errors=False -> List[model]
        return_errors=True  -> (List[model], List[error string])
    """
    if type_name not in SCHEMA_REGISTRY:
        raise KeyError(
            f"未知数据类型 '{type_name}',可选: {list(SCHEMA_REGISTRY.keys())}"
        )

    model_cls, subdirs = SCHEMA_REGISTRY[type_name]
    root = project_root or PROJECT_ROOT

    all_valid: List[BaseModel] = []
    all_errors: List[str] = []

    files_found = False
    for sub in subdirs:
        dir_path = root / sub
        if not dir_path.exists():
            all_errors.append(f"[目录缺失] {sub}/ 不存在(预期在 {dir_path})")
            continue

        for path in sorted(dir_path.glob("*.jsonl")):
            files_found = True
            raw_items = _parse_jsonl(path)
            valid, errs = _validate_items(raw_items, model_cls)
            all_valid.extend(valid)
            all_errors.extend(errs)

    if not files_found:
        all_errors.append(
            f"[无数据文件] {type_name}: 在 {subdirs} 下未找到任何 .jsonl"
        )

    if return_errors:
        return all_valid, all_errors
    return all_valid


# ─────────────────────────────────────────────────────────────
# Convenience function: load all 5 types
# ─────────────────────────────────────────────────────────────


def load_all(
    project_root: Path | None = None,
    return_errors: bool = False,
):
    """Load all 5 categories of data.

    Returns:
        return_errors=False -> Dict[type_name, List[model]]
        return_errors=True  -> (Dict[type_name, List[model]], Dict[type_name, List[str]])
    """
    result: Dict[str, List[BaseModel]] = {}
    errors: Dict[str, List[str]] = {}

    for type_name in SCHEMA_REGISTRY:
        valid, errs = load_type(type_name, project_root, return_errors=True)  # type: ignore
        result[type_name] = valid
        errors[type_name] = errs

    if return_errors:
        return result, errors
    return result


# Typed convenience wrappers (IDE-friendly)
def load_faq(project_root: Path | None = None, return_errors: bool = False):
    return load_type("faq", project_root, return_errors)


def load_cases(project_root: Path | None = None, return_errors: bool = False):
    return load_type("cases", project_root, return_errors)


def load_templates(project_root: Path | None = None, return_errors: bool = False):
    return load_type("templates", project_root, return_errors)


def load_rules(project_root: Path | None = None, return_errors: bool = False):
    return load_type("rules", project_root, return_errors)


def load_test_emails(project_root: Path | None = None, return_errors: bool = False):
    return load_type("test", project_root, return_errors)


__all__ = [
    "PROJECT_ROOT",
    "load_type",
    "load_all",
    "load_faq",
    "load_cases",
    "load_templates",
    "load_rules",
    "load_test_emails",
]
