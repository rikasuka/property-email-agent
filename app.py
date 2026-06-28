"""Streamlit demo front-end.

Maps to the UI requirements in Section 6 of the spec plus the reinforcements in Section 6 of the revision notes:
  - "Agent execution flow" rendered as a visual timeline (each node lit up, showing in/out/confidence/degradation)
  - Retrieved content shown with similarity score + source highlight
  - Japanese approval four-column comparison (original / customer-email Japanese translation / reply draft / draft Japanese translation)
  - High risk highlighted in red + cannot be Approve'd directly (secondary confirmation)
  - One-click "load sample email and run" (with cached fallback)

Launch: streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# allow app.py to import src
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

from src.cached_responses import DEMO_EMAILS, get_cached_response, get_demo_email
from src.llm_provider import get_provider
from src.rag import build_index
from src.workflow import build_graph  # noqa: F401  (kept for import-parity; eval entry)
from src.v2.i18n import (DEFAULT_LANG, LANGS, tr, tr_cat, tr_decision,
                         tr_level, tr_step)

# Front/back separation: when API_BASE_URL is set, the Streamlit UI is a pure HTTP frontend and the
# FastAPI backend owns LangGraph; otherwise it drives the graph in-process (the original standalone
# demo). Both modes flow through the SAME AgentClient, so the rest of this file is mode-agnostic.
# The client is built ONCE and cached as a resource (graph build / HTTP base are process-level).
from backend.client import make_agent_client

# Historical note: a process-wide _SESSION_EPOCH used to be stamped into every real-run thread_id
# ("demo-<id>-e<epoch>-r<seq>") to dodge a stale-checkpoint collision -- a browser refresh reset the
# seq, rebuilt a thread_id that STILL EXISTED in checkpoints.sqlite (already resumed with
# decision=approve), and LangGraph's interrupt() then re-read that persisted resume value, greying out
# Approve/Edit/Reject the instant a JA high-risk email finished. That hazard is now handled at the
# source: the AgentClient mints a uuid4 task_id per run (== the LangGraph thread_id), which is
# globally unique across browser sessions and server restarts, so a fresh run can never rehydrate a
# stale already-decided checkpoint. The epoch is therefore retired.

# First load: build the knowledge-base index (cached, avoids recomputing on every rerun)
@st.cache_resource
def init_kb():
    n = build_index()
    return n


@st.cache_resource
def init_agent_client():
    """Build (or connect to) the agent client ONCE.

    Returns an AgentClient whose concrete type depends on API_BASE_URL: HttpAgentClient when set
    (frontend -> FastAPI backend), DirectAgentClient otherwise (in-process graph, offline demo).
    Both expose the same start_review/get_review/resume_review surface, so callers stay mode-agnostic.
    """
    return make_agent_client()


def _is_http_mode() -> bool:
    """True when the UI is talking to the FastAPI backend over HTTP (front/back separated)."""
    import os
    return bool(os.getenv("API_BASE_URL", "").strip())


def parse_uploaded_email(name: str, data: bytes) -> str | None:
    """Parse an uploaded local email document into plain-text body.

    Supports (requirement: front-end may EITHER upload a local email doc OR paste manually):
      - .txt / .md : decoded as UTF-8 plain text (CJK robust; latin-1 fallback).
      - .eml       : RFC822 mail parsed with the stdlib `email` module (policy.default), MIME-decoded
                     subject headers (RFC2047) + the text/plain part body. Multi-language safe.
    Returns the body text on success, or None if the format is unsupported / unreadable (the caller
    surfaces a friendly message instead of crashing the demo). No heavy third-party deps -- stdlib only.
    """
    import email as _email
    from email import policy as _policy

    lower = (name or "").lower()
    try:
        if lower.endswith(".eml"):
            msg = _email.message_from_bytes(data, policy=_policy.default)
            # Prefer the text/plain part (a client's actual message); skip attachments.
            body = None
            if msg.is_multipart():
                for part in msg.walk():
                    if (part.get_content_type() == "text/plain"
                            and part.get_content_disposition() != "attachment"):
                        body = part.get_content()
                        break
                if body is None:  # no text/plain -> last resort: concat all text/* parts
                    body = "\n".join(p.get_content() for p in msg.walk()
                                     if p.get_content_maintype() == "text")
            else:
                body = msg.get_content()
            subject = msg["subject"]
            # The .eml subject prefix is a UI-visible string -> localize it. parse_uploaded_email is a
            # module-level helper called during the main script run, so session_state["lang"] is already
            # resolved; fall back to DEFAULT_LANG for safety (e.g. import-time or off-script calls).
            _ui_lang = st.session_state.get("lang", DEFAULT_LANG)
            if subject:
                text = tr(_ui_lang, "input.eml_subject", subject=subject) + "\n\n" + (body or "")
            else:
                text = body or ""
            return text.strip() or None
        if lower.endswith((".txt", ".md")):
            try:
                return data.decode("utf-8").strip() or None
            except UnicodeDecodeError:
                return data.decode("latin-1").strip() or None
        return None  # unsupported extension -> caller shows a hint
    except Exception:  # noqa: BLE001 - never let a bad upload crash the demo
        return None


def _state_from_cached(cached: dict, demo: dict, email_text: str) -> dict:
    """Adapt the cached snapshot into the workflow state shape so the UI can render it uniformly."""
    # Timeline NOTE strings are UI-visible (sec6 caption), so localize them via note.cached.* keys.
    # This fn runs during the main script body where session_state["lang"] is already set; DEFAULT_LANG
    # fallback covers any off-script / import-time call. Notes pass straight to the timeline renderer.
    _ui_lang = st.session_state.get("lang", DEFAULT_LANG)
    _n_cached = tr(_ui_lang, "note.cached")
    _n_routing = tr(_ui_lang, "note.cached.routing")
    _n_bm25 = tr(_ui_lang, "note.cached.bm25")
    _n_self_rag = tr(_ui_lang, "note.cached.self_rag_ok")
    _n_review = tr(_ui_lang, "note.cached.review_aid")
    return {
        "email_text": email_text,
        "email_id": demo["id"],
        "language": cached["language"],
        "classification": cached["classification"],
        "rag_context": cached["rag"],
        "rag_sufficient": len(cached["rag"]) > 0,
        "draft": cached["draft"],
        "draft_ja": cached["draft_ja"],
        "email_ja": cached["email_ja"],
        "risk": cached["risk"],
        "recommended_questions": cached.get("recommended_questions"),
        # degraded = an unexpected fallback/degradation occurred (semantics in LLMResult). High risk is NOT degradation --
        # that is correctly detecting high risk; on-site display should show "🔴 high risk", not "⚠️ degraded". Previously this
        # counted risk==High toward degraded, which made high-risk fallback emails falsely light the degradation lamp and mislead the demo.
        "degraded": any(v.get("degraded") for v in
                        (cached["language"], cached["classification"])),
        # Align the cached timeline with the real 9 nodes (previously only 4 steps were listed, dropping the demo's soul --
        # draft generation + Japanese four-column -- from the timeline; that is a "selling-point break": the offline fallback
        # mode ended up hiding the very steps that should be showcased).
        "timeline": [
            {"step": "language_detection", "output": cached["language"],
             "latency_ms": 0, "degraded": cached["language"].get("degraded", False),
             "note": _n_cached},
            {"step": "classification", "output": cached["classification"],
             "latency_ms": 0, "degraded": cached["classification"].get("degraded", False),
             "note": _n_cached},
            {"step": "route", "output": {"category": cached["classification"].get("category"),
                                         "next": "rag_retrieval"},
             "latency_ms": 0, "degraded": False, "note": _n_routing},
            {"step": "rag_retrieval", "output": {"hits": len(cached["rag"]),
                                                 "results": cached["rag"]},
             "latency_ms": 0, "degraded": False, "note": _n_bm25},
            {"step": "draft_generation", "output": {"draft": cached["draft"]},
             "latency_ms": 0, "degraded": False, "note": _n_self_rag},
            {"step": "translate_email_to_ja", "output": {"translation": cached["email_ja"]},
             "latency_ms": 0, "degraded": False, "note": _n_review},
            {"step": "translate_draft_to_ja", "output": {"translation": cached["draft_ja"]},
             "latency_ms": 0, "degraded": False, "note": _n_review},
            {"step": "risk_review", "output": cached["risk"], "latency_ms": 0,
             "degraded": False, "note": _n_cached},
        ],
        "human_decision": "",
        "final_reply": "",
    }


# --------------------------------------------------------------------------- #
# Language selection (feedback #106: JA/ZH/EN, default JA). The selector is the FIRST thing in the
# sidebar so it renders before any other widget; its value lives in session_state["lang"]. Widget
# KEYS are deliberately language-agnostic (e.g. email_text::<id>, confirm_high::<nonce>), so a
# language switch reruns the script and re-renders all chrome in the new language WITHOUT losing the
# in-progress email body, result panel, or approval state. Only display strings go through tr().
#
# Resolve the active language ONCE per script run, BEFORE set_page_config -- reading session_state is
# not a Streamlit command (it touches no widget), so it's safe ahead of the first st.* call, and this
# lets the browser-tab title localize to the chosen language too.
if "lang" not in st.session_state:
    st.session_state["lang"] = DEFAULT_LANG
LANG = st.session_state["lang"]

st.set_page_config(page_title=tr(LANG, "page.title"), page_icon="🏢", layout="wide")

st.title(tr(LANG, "title"))
st.caption(tr(LANG, "caption"))

# Sidebar: language + environment status
with st.sidebar:
    # Language selector FIRST. on_change + rerun re-renders the whole page in the new language;
    # because widget keys are language-agnostic, no state is lost.
    st.selectbox(
        tr(LANG, "sidebar.lang_label"),
        options=[c for c, _ in LANGS],
        format_func=lambda c: dict(LANGS).get(c, c),
        index=[c for c, _ in LANGS].index(LANG) if LANG in [c for c, _ in LANGS] else 0,
        key="lang",
    )
    st.divider()
    st.header(tr(LANG, "sidebar.env_status"))
    n_docs = init_kb()
    st.metric(tr(LANG, "sidebar.kb_docs"), n_docs)
    provider = get_provider()
    mode = tr(LANG, "sidebar.mode.openai" if getattr(provider, "name", "") == "openai"
              else "sidebar.mode.deterministic")
    st.metric(tr(LANG, "sidebar.llm_mode"), mode)
    if getattr(provider, "name", "") == "deterministic":
        st.warning(tr(LANG, "sidebar.deterministic_warn"))
    # Architecture mode banner: HTTP-separated (frontend -> FastAPI backend) vs in-process standalone.
    if _is_http_mode():
        st.info(tr(LANG, "sidebar.http_mode"))
    else:
        st.caption(tr(LANG, "sidebar.direct_mode"))
    st.divider()
    st.markdown(f"**{tr(LANG, 'sidebar.demo_tips_title')}**")
    st.markdown(tr(LANG, "sidebar.demo_tips.1"))
    st.markdown(tr(LANG, "sidebar.demo_tips.2"))
    st.markdown(tr(LANG, "sidebar.demo_tips.3"))
    st.markdown(tr(LANG, "sidebar.demo_tips.4"))

# --------------------------------------------------------------------------- #
# Input area
# --------------------------------------------------------------------------- #
st.subheader(tr(LANG, "input.heading"))
col1, col2 = st.columns([3, 2])
with col1:
    choice = st.selectbox(
        tr(LANG, "input.sample_label"),
        options=[(e["id"], f"{e['id']}  [{e['expected']['category']}/{e['expected']['risk_level']}] {e['subject']}") for e in DEMO_EMAILS],
        format_func=lambda x: x[1],
        index=0,
    )
    selected_id = choice[0]
    demo = get_demo_email(selected_id)
    # Streamlit ignores `value` once a widget key already lives in session_state, so a STATIC key
    # would freeze this box to the first sample's body and never update when the user picks another
    # email -- and worse, the returned local would silently carry that stale body into the run.
    # Encode the selected id into the key so picking another sample yields a FRESH widget that
    # re-initializes from the new body (Streamlit's "reset a dependent widget from its master" pattern).
    #
    # Edit-persistence subtlety (verified via isolated AppTest): a dynamic key ALONE loses a manual
    # edit when you switch away and back -- Streamlit deletes a widget's session_state the run after
    # that widget stops being rendered, so re-rendering email_text::<id> on return starts fresh from
    # `value=`. To keep the user's edit, mirror it into an INDEPENDENT slot (email_edit::<id>) that is
    # NOT a widget key (so that cleanup cannot touch it), seed it from the sample body, sync it on
    # every change via on_change, and read value= from it. Switching away/back now restores the edit.
    _edit_slot = f"email_edit::{selected_id}"
    if _edit_slot not in st.session_state:
        st.session_state[_edit_slot] = demo["body"]

    # Requirement: support BOTH "upload a local sample email document" AND "paste manually".
    # The uploader sits BEFORE the text area so an upload's rerun reflows in the right order:
    # parse -> write _edit_slot -> the text area below reads value=_edit_slot in the SAME run and
    # shows the uploaded body immediately (no extra rerun, no stale-box flash).
    uploaded = st.file_uploader(
        tr(LANG, "input.uploader_label"),
        type=["txt", "md", "eml"],
        help=tr(LANG, "input.uploader_help"),
        key=f"uploader::{selected_id}",
    )
    if uploaded is not None:
        try:
            raw = uploaded.read()
        finally:
            try:
                uploaded.seek(0)
            except Exception:  # noqa: BLE001 - some in-memory buffers lack seek
                pass
        parsed = parse_uploaded_email(uploaded.name, raw)
        if parsed is None:
            st.warning(tr(LANG, "input.upload_parse_fail"))
        else:
            # Load the parsed body into the edit slot (durable) AND the live widget key, so the text
            # area shows it this run and a subsequent run keeps it. RAG retrieval auto-triggers on run
            # because node_retrieve_v2 uses email_text as its query (single source of truth).
            st.session_state[_edit_slot] = parsed
            st.session_state[f"email_text::{selected_id}"] = parsed
            st.success(tr(LANG, "input.upload_success", name=uploaded.name, n=len(parsed)))

    def _sync_email_edit():
        st.session_state[_edit_slot] = st.session_state[f"email_text::{selected_id}"]

    email_text = st.text_area(tr(LANG, "input.body_label"), value=st.session_state[_edit_slot], height=180,
                              key=f"email_text::{selected_id}", on_change=_sync_email_edit)



with col2:
    st.markdown(tr(LANG, "runmode.title"))
    run_cached = st.button(tr(LANG, "runmode.cached_btn"), help=tr(LANG, "runmode.cached_help"))
    run_real = st.button(tr(LANG, "runmode.real_btn"), help=tr(LANG, "runmode.real_help"))
    st.markdown("---")
    # Domain values (expected language/category/risk) are localized via the tr_* helpers; unknown
    # values pass through verbatim. email_lang here is the EXPECTED detected language of the email
    # (zh/en/ja/ko), distinct from the UI language.
    st.markdown(tr(LANG, "runmode.expected",
                   email_lang=demo["expected"]["language"],
                   email_cat=tr_cat(LANG, demo["expected"]["category"]),
                   email_risk=tr_level(LANG, demo["expected"]["risk_level"])))

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
if run_cached or run_real:
    # Bump a per-result nonce so the four-column approval panel + edit box get FRESH widget keys on
    # each run. Streamlit ignores a widget's `value=` once its key already lives in session_state, AND
    # popping a key mid-run then st.rerun() does NOT reliably reset it (the frontend re-pushes its
    # retained value). A fresh key per result is the only robust reset -- this is exactly why the input
    # box above uses email_text::<id> instead of a static key. Without it, the panel freezes on whichever
    # sample was run FIRST: the timeline/cards update to the new sample while the panel keeps the old
    # sample's text (a visible cross-email bleed in the live demo). The nonce is bumped ONLY here on a
    # result-write, so it stays stable across the approve/edit/reset reruns of THIS result -- meaning the
    # editable edit_box preserves the user's in-progress draft within one result, while a NEW run yields a
    # new nonce and a freshly-seeded box.
    st.session_state["_result_nonce"] = st.session_state.get("_result_nonce", 0) + 1
    # The high-risk checkbox is nonce-keyed (confirm_high::<nonce>); clear ANY lingering one from a prior
    # result so a previous sample's confirmation cannot bleed into this run. just_decided is the toast flag.
    for _k in [k for k in list(st.session_state) if k == "just_decided" or k.startswith("confirm_high::")]:
        st.session_state.pop(_k, None)

    if run_cached:
        # Cached mode: render the fallback snapshot directly (corresponds to revision notes Section C "prebuilt fallback email")
        cached = get_cached_response(selected_id)
        if cached:
            st.session_state["result"] = {
                "mode": "cached", "email_id": selected_id,
                "state": _state_from_cached(cached, demo, email_text),
            }
        else:
            st.error(tr(LANG, "run.no_cache"))

    if run_real:
        # Real mode: drive the agent via the client (HTTP backend when API_BASE_URL set, else in-process
        # graph). The client owns task_id generation (uuid4 -> also the LangGraph thread_id), which
        # supersedes the old _SESSION_EPOCH+r<seq> scheme: uuid4 uniqueness across server restarts /
        # browser sessions removes the stale-checkpoint collision that scheme guarded against. The graph
        # still interrupts at human_approval; client.start_review returns status=paused + the pre-interrupt
        # state, so the result panel renders identically to the old direct-graph path.
        with st.spinner(tr(LANG, "run.spinner")):
            client = init_agent_client()
            try:
                out = client.start_review(email_text, email_id=selected_id)
            except Exception as exc:  # noqa: BLE001
                st.error(tr(LANG, "run.exception", exc=exc))
                out = None
            if out and out.get("status") != "unknown":
                state = {
                    "email_text": email_text, "email_id": selected_id,
                    "language": out.get("language", {}),
                    "classification": out.get("classification", {}),
                    "rag_context": out.get("rag_context", []),
                    "rag_sufficient": out.get("rag_sufficient", True),
                    "draft": out.get("draft", ""),
                    "draft_ja": out.get("draft_ja", ""),
                    "email_ja": out.get("email_ja", ""),
                    "risk": out.get("risk", {}),
                    "recommended_questions": out.get("recommended_questions"),
                    "injection_blocked": out.get("injection_blocked", False),
                    "degraded": out.get("degraded", False),
                    "timeline": out.get("timeline", []),
                    "human_decision": "",
                    "final_reply": "",
                }
                st.session_state["result"] = {
                    "mode": "real", "email_id": selected_id, "state": state,
                    "paused": out.get("status") == "paused", "task_id": out.get("task_id"),
                }
    st.rerun()

# --------------------------------------------------------------------------- #
# Results display
# --------------------------------------------------------------------------- #
if "result" in st.session_state:
    res = st.session_state["result"]
    state = res["state"]
    # Per-result nonce: every run bumps _result_nonce, so suffixing the display widgets' keys with it
    # makes the four-column panel + edit box + confirm checkbox RE-SEED from this run's state instead of
    # reusing the previous run's retained value (Streamlit ignores value= for a key already in
    # session_state, and pop+rerun does not reliably clear it). The nonce is stable across the
    # approve/edit/reset reruns of THIS result, so edit_box keeps the user's in-progress draft within a
    # result, while a fresh run yields fresh widgets. (See the matching bump in the Run section above.)
    _nonce = st.session_state.get("_result_nonce", 0)
    # ③ flash the human decision just recorded. Section 5 sets session_state["just_decided"] then
    # reruns; a st.success() inside that block would be dropped by the rerun, so the user would see no
    # feedback at all. Surface it once here at the top of the result view, then clear the flag.
    # Mode-aware copy: cached mode does NOT write SQLite, so don't claim it did.
    if st.session_state.get("just_decided"):
        _persist_note = tr(LANG, "result.persist_sqlite") if res.get("mode") == "real" \
            else tr(LANG, "result.persist_cached")
        st.success(tr(LANG, "result.just_decided",
                      decision=tr_decision(LANG, st.session_state['just_decided']),
                      persist_note=_persist_note))
        st.session_state.pop("just_decided", None)
    mode_label = tr(LANG, "result.mode_cached") if res["mode"] == "cached" \
        else tr(LANG, "result.mode_real")
    degraded = state.get("degraded", False) or any(
        s.get("degraded") for s in state.get("timeline", []))
    tag = tr(LANG, "result.tag_degraded") if degraded else tr(LANG, "result.tag_ok")
    st.info(tr(LANG, "result.mode_status", mode=mode_label, tag=tag))

    # 2. Classification and risk cards
    st.subheader(tr(LANG, "sec2.heading"))
    c1, c2, c3, c4 = st.columns(4)
    cls = state.get("classification", {})
    email_lang = state.get("language", {})   # NOTE: 'email_lang' (the detected language DICT),
                                             # deliberately NOT named 'lang' — that would SHADOW the
                                             # module-level UI-language constant LANG and break every
                                             # tr(LANG, ...) call below in this result block.
    risk = state.get("risk", {})
    c1.metric(tr(LANG, "sec2.metric_language"), email_lang.get("language", "?"),
              f"conf {email_lang.get('confidence', 0):.2f}")
    c2.metric(tr(LANG, "sec2.metric_category"),
              tr_cat(LANG, cls.get("category", "?")),
              f"conf {cls.get('confidence', 0):.2f}")
    level = risk.get("level", "?")
    c3.metric(tr(LANG, "sec2.metric_risk"), tr_level(LANG, level),
              tr(LANG, "sec2.metric_delta_blocker") if risk.get("blocker")
              else tr(LANG, "sec2.metric_delta_ok"))
    if state.get("rag_sufficient") is False:
        c4.metric(tr(LANG, "sec2.selfrag_label"),
                  tr(LANG, "sec2.selfrag_insufficient"),
                  tr(LANG, "sec2.selfrag_hint"))
    else:
        c4.metric(tr(LANG, "sec2.metric_hits"), len(state.get("rag_context", [])))

    # 3. Retrieved content (similarity + source)
    st.subheader(tr(LANG, "sec3.heading"))
    for i, hit in enumerate(state.get("rag_context", []), 1):
        sim = hit.get("similarity", 0)
        with st.expander(tr(LANG, "sec3.hit_expander", i=i, sim=sim,
                            src=hit.get("source", "?"))):
            st.write(hit.get("content", ""))

    # 4. Japanese approval four-column comparison (spec Section 5.7)
    st.subheader(tr(LANG, "sec4.heading"))
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        st.markdown(tr(LANG, "sec4.col1_title"))
        st.text_area(tr(LANG, "sec4.orig_label"), value=email_text[:500], height=120, disabled=True,
                     key=f"orig::{_nonce}")
        st.text_area(tr(LANG, "sec4.email_ja_label"), value=state.get("email_ja", ""), height=80,
                     disabled=True, key=f"email_ja::{_nonce}")
    with tcol2:
        st.markdown(tr(LANG, "sec4.col2_title"))
        st.text_area(tr(LANG, "sec4.draft_label"), value=state.get("draft", ""), height=120,
                     disabled=True, key=f"draft::{_nonce}")
        st.text_area(tr(LANG, "sec4.draft_ja_label"), value=state.get("draft_ja", ""), height=80,
                     disabled=True, key=f"draft_ja::{_nonce}")

    # 5. Approval area (HITL)
    st.subheader(tr(LANG, "sec5.heading"))
    high_lock = risk.get("blocker", False)
    # ④ once a human decision is recorded, freeze the three action buttons so a stray second click
    #    can't silently overwrite it (e.g. Approve then Reject -> final_reply becomes empty).
    decided = bool(state.get("human_decision"))
    if decided:
        # The decided-lock would otherwise freeze the buttons for EVERY subsequent rerun (a browser
        # refresh or clicking any other widget re-runs the script with human_decision still set), so
        # the demo would look "stuck -- buttons greyed, can't click" after the first decision. Provide
        # an explicit RESET that clears the recorded decision so the user can re-approve / re-edit /
        # re-reject (or run another email) without a full page reload.
        st.info(tr(LANG, "sec5.decided_info",
                   decision=tr_decision(LANG, state.get('human_decision'))))
        if st.button(tr(LANG, "sec5.reset_btn")):
            st.session_state["result"]["state"]["human_decision"] = ""
            st.session_state["result"]["state"]["final_reply"] = ""
            # confirm_high is nonce-keyed (confirm_high::<nonce>); clear whichever nonce this result
            # is currently on so the high-risk gate re-arms after a decision reset.
            st.session_state.pop(f"confirm_high::{_nonce}", None)
            st.rerun()
    if high_lock:
        st.error(tr(LANG, "sec5.highrisk_error"))
        if risk.get("reasons"):
            st.write(tr(LANG, "sec5.reasons_title"), "; ".join(risk["reasons"]))
        # Recommended follow-up questions (revision notes Section 5.9)
        if state.get("recommended_questions") or res["mode"] == "cached":
            qs = state.get("recommended_questions") or [
                tr(LANG, "sec5.fallback_q.1"),
                tr(LANG, "sec5.fallback_q.2"),
            ]
            st.write(tr(LANG, "sec5.checklist_title"))
            for q in qs:
                st.write(f"- {q}")
        # ② render the confirmation checkbox BEFORE Approve and drive Approve's disabled from the
        #    checkbox's RETURN VALUE. Previously Approve sat above the checkbox and read
        #    session_state["confirm_high"] one rerun behind, so the first confirmation still left
        #    Approve disabled until a second interaction. The explicit key also lets the cross-sample
        #    pop block (section Run) reset it cleanly when a new email is run.
        confirmed = st.checkbox(tr(LANG, "sec5.confirm_checkbox"), key=f"confirm_high::{_nonce}", disabled=decided)
    else:
        confirmed = True

    approved = st.button(tr(LANG, "sec5.approve_btn"), disabled=(high_lock and not confirmed) or decided)
    edited = st.text_area(tr(LANG, "sec5.edit_box_label"), value=state.get("draft", ""),
                          height=120, key=f"edit_box::{_nonce}", disabled=decided)
    edit_btn = st.button(tr(LANG, "sec5.edit_btn"), disabled=decided)
    reject_btn = st.button(tr(LANG, "sec5.reject_btn"), disabled=decided)

    if approved or edit_btn or reject_btn:
        decision = "approve" if approved else ("edit" if edit_btn else "reject")
        if res["mode"] == "real" and res.get("paused"):
            # Real mode: resume via the client (HTTP backend or in-process, same surface). The client's
            # resume_review is idempotent, so a stray double-click cannot corrupt state. task_id (==
            # LangGraph thread_id) was minted at start_review time and stored on the result.
            client = init_agent_client()
            resumed = client.resume_review(res["task_id"], decision=decision, edited_draft=edited)
            # Re-pack the resumed state into the AgentState-shaped dict the result panel reads. On done,
            # human_decision + final_reply are the authoritative outcome.
            st.session_state["result"]["state"] = {
                "email_text": state.get("email_text", ""), "email_id": res.get("email_id", ""),
                "language": resumed.get("language", state.get("language", {})),
                "classification": resumed.get("classification", state.get("classification", {})),
                "rag_context": resumed.get("rag_context", state.get("rag_context", [])),
                "rag_sufficient": resumed.get("rag_sufficient", state.get("rag_sufficient", True)),
                "draft": resumed.get("draft", state.get("draft", "")),
                "draft_ja": resumed.get("draft_ja", state.get("draft_ja", "")),
                "email_ja": resumed.get("email_ja", state.get("email_ja", "")),
                "risk": resumed.get("risk", state.get("risk", {})),
                "recommended_questions": resumed.get("recommended_questions",
                                                     state.get("recommended_questions")),
                "degraded": resumed.get("degraded", state.get("degraded", False)),
                "timeline": resumed.get("timeline", state.get("timeline", [])),
                "human_decision": resumed.get("human_decision") or decision,
                "final_reply": resumed.get("final_reply", ""),
            }
            st.session_state["result"]["paused"] = False
        else:
            # Cached mode: settle the final result directly
            final = edited if decision == "edit" else ("" if decision == "reject" else state.get("draft", ""))
            st.session_state["result"]["state"]["human_decision"] = decision
            st.session_state["result"]["state"]["final_reply"] = final
        # ③ record the decision and rerun; the confirmation toast is rendered at the top of the NEXT
        #    run from this flag (see the top of the result block) -- a st.success() here would be
        #    discarded by the rerun below and the user would see no feedback at all.
        st.session_state["just_decided"] = decision
        st.rerun()

    # 6. Decision timeline (the soul of the demo)
    st.subheader(tr(LANG, "sec6.heading"))
    timeline = state.get("timeline", [])
    for step in timeline:
        col, deg = st.columns([1, 4])
        with col:
            color = "🔴" if step.get("degraded") else "🟢"
            st.markdown(f"{color} **{tr_step(LANG, step['step'])}**")
            st.caption(f"{step.get('latency_ms', 0):.0f} ms")
        with deg:
            if step.get("note"):
                st.caption(step["note"])
            st.json(step.get("output", {}), expanded=False)

    # Final reply
    final = state.get("final_reply")
    if final is not None and st.session_state.get("result", {}).get("mode") == "cached" and \
       state.get("human_decision"):
        st.subheader(tr(LANG, "sec7.heading"))
        st.code(final or tr(LANG, "sec7.rejected"), language="markdown")

else:
    st.info(tr(LANG, "empty.hint"))
