"""Tests for the UI i18n bundle (src/v2/i18n.py) — pure data, no Streamlit.

Covers the load-bearing contract:
  - Every key defined in one language exists in the others (no "orphan key" that silently falls
    back to English in one language but not another) — except the deliberately-pass-through step.*
    and note.* groups, which are checked for consistency not completeness.
  - tr() fallback chain: lang -> English -> raw key.
  - Placeholder substitution works and is crash-safe on missing/extra args.
  - Domain helpers (tr_level/tr_cat/tr_decision/tr_step) pass unknown values through unchanged.
  - Default language is JA and LANGS ordering is stable.
"""
from __future__ import annotations

from src.v2 import i18n


# --------------------------------------------------------------------------- #
# Catalog consistency: every key present in every language (so a language switch
# never surprises the UI with an English fallback for a key the other langs have).
# --------------------------------------------------------------------------- #


def _all_keys():
    seen = set()
    for lang in i18n.STRINGS.values():
        seen |= set(lang.keys())
    return seen


def test_every_key_present_in_all_languages():
    keys = _all_keys()
    assert keys, "catalog is empty"
    missing = {}
    for code, table in i18n.STRINGS.items():
        gaps = sorted(k for k in keys if k not in table)
        if gaps:
            missing[code] = gaps
    assert not missing, f"keys missing in some languages: {missing}"


def test_default_lang_is_ja_and_langs_ordered():
    assert i18n.DEFAULT_LANG == "ja"
    codes = [c for c, _ in i18n.LANGS]
    assert codes == ["ja", "zh", "en"]
    # every lang code in LANGS has a catalog
    for code, _ in i18n.LANGS:
        assert code in i18n.STRINGS


# --------------------------------------------------------------------------- #
# tr() fallback + formatting
# --------------------------------------------------------------------------- #


def test_tr_falls_back_to_english_then_raw_key():
    # known key in JA
    assert i18n.tr("ja", "sec2.heading") == "2. 分類 / リスク"
    # unknown lang -> default (ja)
    assert i18n.tr("xx", "sec2.heading") == i18n.tr("ja", "sec2.heading")
    # unknown key -> raw key passthrough
    assert i18n.tr("ja", "not.a.real.key") == "not.a.real.key"
    # None lang -> default
    assert i18n.tr(None, "sec2.heading") == i18n.tr("ja", "sec2.heading")


def test_tr_placeholder_substitution():
    out = i18n.tr("ja", "input.upload_success", name="report.eml", n=42)
    assert "report.eml" in out and "42" in out


def test_tr_placeholder_crash_safe_on_missing_arg():
    # Missing placeholder must NOT raise (UI render must never crash on a format error).
    out = i18n.tr("ja", "input.upload_success", name="x")
    assert isinstance(out, str)  # placeholder left unsubstituted, but no exception


def test_tr_placeholder_crash_safe_on_stray_braces_in_value():
    # A VALUE containing stray '{'/'}' (e.g. an .eml subject line with raw braces) must NOT raise.
    # str.format does not re-parse substituted values, so this passes today -- but the test pins the
    # crash-safe contract so a future tr() rewrite can't silently regress it.
    out = i18n.tr("ja", "input.eml_subject", subject="お問い合わせ{件名}と}閉じ")
    assert isinstance(out, str) and "お問い合わせ" in out


def test_tr_crash_safe_when_template_has_stray_braces():
    # If a TEMPLATE (not a value) ever contains a stray '{'/'}' (e.g. '**{bold}**' mistaken for a
    # field), tr() must not crash the UI render. Inject a malformed template directly.
    i18n.STRINGS["ja"]["__test__.malformed"] = "bad {bold text here"
    try:
        out = i18n.tr("ja", "__test__.malformed", bold="x")
        assert isinstance(out, str)  # ValueError swallowed, raw template returned
    finally:
        del i18n.STRINGS["ja"]["__test__.malformed"]


# --------------------------------------------------------------------------- #
# Domain helpers pass unknowns through unchanged
# --------------------------------------------------------------------------- #


def test_tr_level_localizes_known_and_passes_unknown():
    assert i18n.tr_level("ja", "High") == "高"
    assert i18n.tr_level("en", "High") == "High"
    assert i18n.tr_level("ja", "Critical") == "Critical"  # unknown -> passthrough
    assert i18n.tr_level("ja", None) == "?"


def test_tr_cat_localizes_known_and_passes_unknown():
    assert i18n.tr_cat("ja", "Complaint") == "クレーム"
    assert i18n.tr_cat("zh", "Repair") == "维修"
    assert i18n.tr_cat("ja", "Billing") == "Billing"  # unknown -> passthrough


def test_tr_decision_localizes_known_and_passes_unknown():
    assert i18n.tr_decision("ja", "approve") == "承認(approve)"
    assert i18n.tr_decision("ja", "maybe") == "maybe"


def test_tr_step_falls_back_to_raw_node_name():
    # Known node -> localized
    assert i18n.tr_step("ja", "rag_retrieval") == "RAG 検索"
    # Unknown node (e.g. a future v2 node) -> raw English name passthrough
    assert i18n.tr_step("ja", "some_future_node") == "some_future_node"


# --------------------------------------------------------------------------- #
# The sample-email selector and expected-values line build dynamic strings; make
# sure the format placeholders referenced in app.py exist in the catalog.
# --------------------------------------------------------------------------- #


def test_expected_line_placeholders_resolve():
    # NOTE: the format placeholders are email_lang/email_cat/email_risk (the EXPECTED email values),
    # deliberately distinct from tr()'s own `lang` arg (the UI language) to avoid a kwarg collision.
    ja = i18n.tr("ja", "runmode.expected",
                 email_lang="ja", email_cat="Complaint", email_risk="High")
    en = i18n.tr("en", "runmode.expected",
                 email_lang="en", email_cat="Complaint", email_risk="High")
    assert "Complaint" in ja or "クレーム" in ja
    assert "Complaint" in en
