import json
from html import escape
import pandas as pd
import streamlit as st
import config
from modules import policy_engine as pe
from modules.ai_engine import ProviderManager
from modules.content_moderation import evaluate_text
from utils import ui
from utils.helpers import df_to_safe_csv
from utils.validators import ValidationError, validate_csv, validate_text


def _render_result(out: dict, case_id: str):
    r, meta = out["result"], out["meta"]
    st.markdown(f'<div class="tl-card"><div class="tl-label">Case ID</div><span class="mono">{escape(case_id)}</span><br><br>'
                + ui.badge(r["decision"]) + ui.badge("Severity: " + r["severity"]) +
                "".join(ui.badge(pe.CATEGORIES[c]["label"], "muted") for c in r["categories"]) + "</div>", unsafe_allow_html=True)
    ui.verdict_banner(r["decision"], r["categories"], {k: v["label"] for k, v in pe.CATEGORIES.items()})
    ui.show_meta(meta, r.get("confidence"))
    if meta["analysis_mode"] != "ai":
        ui.note("This used simple keyword rules, not AI. For judgement on tone and context, enable an API key and check Overview → Test AI providers now.", "warn")
    c1, c2 = st.columns(2)
    with c1:
        ui.label_value("Evidence excerpt", r.get("evidence", "") or "None: nothing in the text was flagged.")
        st.write("")
        ui.label_value("Context assessed", str(r.get("context", "none")).replace("_", " "))
    with c2:
        ui.label_value("Explanation", r["explanation"])
        st.write("")
        ui.label_value("Recommended action", r["recommended_action"])
    with st.expander("Local screening signals"):
        st.json(out["signals"])


def render():
    ui.page_header("Content Moderation Lab", "Hybrid evaluation: text cleaning, regex rules, VADER sentiment, and contextual AI judgement. "
                   "Sensitive topics are not violations by themselves.", "Module 02")
    mgr = ProviderManager()
    cfg = mgr.configured()
    use_ai = st.toggle("Use AI providers (Gemini, Groq fallback)", value=mgr.any_configured(), disabled=not mgr.any_configured(),
                       help="Disabled when no API key is configured; local rule-based screening is used instead.")
    if not mgr.any_configured():
        ui.note("No AI provider key found. Running in local rule-based mode. Add GEMINI_API_KEY and/or GROQ_API_KEY to enable AI evaluation.", "warn")
    tab1, tab2 = st.tabs(["Single text", "Batch CSV"])

    with tab1:
        with st.form("mod_single"):
            text = st.text_area("Content to evaluate", height=160, max_chars=config.MAX_TEXT_CHARS,
                                placeholder="Paste a comment, post, or message…")
            source = st.text_input("Source label (optional)", value="manual", max_chars=60)
            go = st.form_submit_button("Evaluate", type="primary")
        if go:
            try:
                clean = validate_text(text, "Content")
            except ValidationError as e:
                st.error(str(e))
            else:
                with st.spinner("Evaluating…"):
                    out = evaluate_text(clean, mgr, use_ai)
                    cid = pe.save_result("moderation", source.strip() or "manual", clean, out["result"], out["meta"], "decision",
                                         details={"signals": out["signals"], "context": out["result"].get("context")})
                st.session_state["mod_last"] = (out, cid)
        if st.session_state.get("mod_last"):
            out, cid = st.session_state["mod_last"]
            _render_result(out, cid)
            payload = {"case_id": cid, **out["result"], "provider": out["meta"]["provider"], "analysis_mode": out["meta"]["analysis_mode"]}
            st.download_button("Download result (JSON)", json.dumps(payload, indent=2), f"{cid}.json", "application/json")

    with tab2:
        st.caption(f"CSV with a `text` column (optional `source`). Max {config.MAX_CSV_ROWS} rows, {config.MAX_CSV_BYTES // 1024 // 1024} MB.")
        if config.SAMPLE_CSV.exists():
            st.download_button("Download sample CSV", config.SAMPLE_CSV.read_bytes(), "trustline_sample.csv", "text/csv")
        up = st.file_uploader("Upload CSV", type=["csv"])
        if up is not None:
            try:
                df, warns = validate_csv(up.getvalue(), up.name)
            except ValidationError as e:
                st.error(str(e)); df = None
            if df is not None:
                for w in warns:
                    st.warning(w)
                st.write(f"{len(df)} valid rows ready.")
                st.dataframe(df.head(10), use_container_width=True, hide_index=True)
                if st.button("Run batch evaluation", type="primary"):
                    bar, rows, consec, ai_on = st.progress(0.0), [], 0, use_ai
                    for i, row in df.iterrows():
                        out = evaluate_text(row["text"], mgr if ai_on else None, ai_on)
                        if ai_on and out["meta"]["analysis_mode"] != "ai":
                            consec += 1
                            if consec >= config.AI_CIRCUIT_BREAKER:
                                ai_on = False
                                st.warning("AI failed repeatedly; remaining rows use local rule-based screening.")
                        else:
                            consec = 0
                        r, m = out["result"], out["meta"]
                        cid = pe.save_result("moderation", f"batch:{up.name}"[:80] if not row["source"] else row["source"], row["text"],
                                             r, m, "decision", details={"signals": out["signals"]})
                        rows.append({"case_id": cid, "decision": r["decision"], "severity": r["severity"], "categories": ", ".join(r["categories"]),
                                     "evidence": r["evidence"], "explanation": r["explanation"], "recommended_action": r["recommended_action"],
                                     "provider": m["provider"], "analysis_mode": m["analysis_mode"],
                                     "confidence": r.get("confidence"), "text": row["text"]})
                        bar.progress((i + 1) / len(df))
                    st.session_state["mod_batch"] = pd.DataFrame(rows)
        if st.session_state.get("mod_batch") is not None:
            res = st.session_state["mod_batch"]
            st.success(f"Evaluated {len(res)} rows. Results saved as cases.")
            st.dataframe(res, use_container_width=True, hide_index=True)
            st.download_button("Download results (CSV)", df_to_safe_csv(res), "trustline_batch_results.csv", "text/csv")
