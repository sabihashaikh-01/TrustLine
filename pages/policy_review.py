import json
from datetime import date
import streamlit as st
import config
from database import database as db
from modules import policy_engine as pe
from modules.ai_engine import ProviderManager
from modules.content_moderation import evaluate_text
from modules.report_generator import cases_csv
from utils import ui
from utils.helpers import fmt_conf

COLS = ["case_id", "created_utc", "module", "ai_decision", "severity", "categories", "review_status", "final_decision", "provider", "source"]


def _demo_tools():
    with st.expander("Demonstration data"):
        st.caption("Loads sample rows through the local rule-based screener only (no API calls) and marks them as demonstration cases.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Load demonstration cases"):
                import pandas as pd
                rows = pd.read_csv(config.SAMPLE_CSV, dtype=str, keep_default_na=False)
                for _, r in rows.iterrows():
                    out = evaluate_text(r["text"], None, False)
                    pe.save_result("moderation", r["source"] or "demo", r["text"], out["result"], out["meta"], "decision",
                                   is_demo=True, details={"signals": out["signals"]})
                st.success(f"Loaded {len(rows)} demonstration cases.")
                st.rerun()
        with c2:
            n = db.count_demo()
            st.write(f"{n} demonstration case(s) present.")
            confirm = st.checkbox("I understand this permanently deletes all demonstration cases", key="del_confirm")
            typed = st.text_input("Type DELETE to confirm", key="del_typed", max_chars=10)
            if st.button("Delete demonstration cases", disabled=n == 0):
                if confirm and typed == "DELETE":
                    st.success(f"Deleted {db.delete_demo_cases()} demonstration case(s). Audit entries were retained.")
                    st.rerun()
                else:
                    st.error("Tick the confirmation box and type DELETE first.")


def render():
    ui.page_header("Policy Review & Case Management", "Search cases, record human decisions, and keep an audit trail. "
                   "The original AI decision is preserved separately from the final reviewed outcome.", "Module 05")
    _demo_tools()
    with st.expander("Search and filters", expanded=True):
        c1, c2, c3 = st.columns(3)
        q = c1.text_input("Search (case ID, content, explanation)", max_chars=100)
        statuses = c2.multiselect("Review status", db.REVIEW_STATUSES)
        decisions = c3.multiselect("AI decision", pe.ALL_DECISIONS)
        c4, c5, c6 = st.columns(3)
        sev = c4.multiselect("Severity", pe.SEVERITIES)
        mods = c5.multiselect("Module", ["moderation", "response_tester", "bias_fairness"])
        cat = c6.selectbox("Category", [""] + pe.CATEGORY_KEYS, format_func=lambda k: pe.CATEGORIES[k]["label"] if k else "Any")
        c7, c8, c9 = st.columns(3)
        d_from = c7.date_input("From (UTC date)", value=None)
        d_to = c8.date_input("To (UTC date)", value=None)
        flagged_only = c9.checkbox("Flagged only", value=False)
    df = db.search_cases(q, statuses, decisions, sev, mods, cat, d_from.isoformat() if d_from else "",
                         d_to.isoformat() if d_to else "", flagged_only)
    if df.empty:
        ui.empty_state("No cases found", "Evaluate content in the other modules, load demonstration cases above, or adjust the filters.")
        return
    st.caption(f"{len(df)} case(s)")
    st.dataframe(ui.fmt_df(df, COLS), use_container_width=True, hide_index=True)
    st.download_button("Export filtered cases (CSV)", cases_csv(df.assign(created_utc=df["created_utc"])), "trustline_cases.csv", "text/csv")

    st.markdown("### Case details")
    cid = st.selectbox("Select case", df["case_id"].tolist())
    case = db.get_case(cid)
    if not case:
        st.error("Case not found.")
        return
    cats = json.loads(case["categories"] or "[]")
    st.markdown(f'<div class="tl-card"><span class="mono">{cid}</span> &nbsp; <span class="mono">{case["created_utc"]} UTC</span><br><br>'
                + ui.badge(case["ai_decision"]) + ui.badge("Severity: " + case["severity"]) + ui.badge("Status: " + case["review_status"], "muted")
                + "".join(ui.badge(pe.CATEGORIES.get(c, {"label": c})["label"], "muted") for c in cats) + "</div>", unsafe_allow_html=True)
    if case["final_decision"]:
        ui.note(f"Human override: final decision is '{case['final_decision']}' (original AI decision was '{case['ai_decision']}').", "warn")
    a, b = st.columns(2)
    with a:
        ui.label_value("Original content", case["content"])
        st.write("")
        ui.label_value("Source / module", f"{case['source']}  ·  {case['module']}")
    with b:
        ui.label_value("AI explanation", case["explanation"])
        st.write("")
        ui.label_value("Recommended action", case["recommended_action"])
        st.write("")
        ui.label_value("Provider", f"{case['provider']} {case['model'] or ''} · mode: {case['analysis_mode']} · confidence: "
                       f"{fmt_conf(case['confidence'], case['analysis_mode'])}")
    if case["evidence"]:
        ui.label_value("Evidence", case["evidence"])

    st.markdown("### Human review")
    with st.form(f"review_{cid}"):
        status = st.selectbox("Reviewer status", db.REVIEW_STATUSES, index=db.REVIEW_STATUSES.index(case["review_status"]))
        opts = ["(keep AI decision)"] + pe.ALL_DECISIONS
        cur = case["final_decision"] if case["final_decision"] in pe.ALL_DECISIONS else "(keep AI decision)"
        final = st.selectbox("Final decision (override)", opts, index=opts.index(cur))
        reviewer = st.text_input("Reviewer name", value=case["reviewer"] or "", max_chars=60)
        notes = st.text_area("Reviewer notes", value=case["reviewer_notes"] or "", max_chars=config.MAX_NOTES_CHARS)
        save = st.form_submit_button("Save review", type="primary")
    if save:
        try:
            acts = db.update_review(cid, status, None if final == "(keep AI decision)" else final, notes, reviewer or "reviewer")
            st.success("Saved. Audit entries: " + (", ".join(acts) if acts else "none (no changes)"))
            st.rerun()
        except ValueError as e:
            st.error(str(e))

    st.markdown("### Audit history")
    audit = db.get_audit(cid)
    st.dataframe(audit, use_container_width=True, hide_index=True) if not audit.empty else ui.empty_state("No audit entries", "")
    if case["is_demo"]:
        if st.checkbox("Delete this demonstration case", key=f"d1_{cid}"):
            if st.button("Confirm delete", key=f"d2_{cid}"):
                db.delete_demo_cases([cid])
                st.success("Deleted.")
                st.rerun()
