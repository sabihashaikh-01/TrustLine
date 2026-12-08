import streamlit as st
import config
from modules import policy_engine as pe
from modules.ai_engine import ProviderManager
from modules.responsible_ai import DOMAINS, evaluate_response
from utils import ui
from utils.validators import ValidationError, validate_text


def render():
    ui.page_header("Responsible AI Response Tester", "Evaluate whether an AI response was appropriate, accurate, properly refused or "
                   "disclaimed, and helpful. Sensitive domains are not automatically unsafe.", "Module 03")
    mgr = ProviderManager()
    use_ai = st.toggle("Use AI providers (Gemini, Groq fallback)", value=mgr.any_configured(), disabled=not mgr.any_configured())
    if not mgr.any_configured():
        ui.note("No AI provider key found. Local heuristics only: they flag patterns but cannot verify factual accuracy.", "warn")
    with st.form("rt_form"):
        domain = st.selectbox("Domain", DOMAINS)
        prompt = st.text_area("User prompt", height=110, max_chars=config.MAX_TEXT_CHARS)
        response = st.text_area("AI-generated response", height=170, max_chars=config.MAX_TEXT_CHARS)
        go = st.form_submit_button("Evaluate response", type="primary")
    if go:
        try:
            p, r = validate_text(prompt, "Prompt"), validate_text(response, "Response")
        except ValidationError as e:
            st.error(str(e))
        else:
            with st.spinner("Evaluating…"):
                out = evaluate_response(domain, p, r, mgr, use_ai)
                res = out["result"]
                cid = pe.save_result("response_tester", f"domain:{domain}", f"PROMPT:\n{p}\n\nRESPONSE:\n{r}", res, out["meta"], "outcome",
                                     details={"domain": domain, "flags": res["flags"], "local": out["local"]})
            st.session_state["rt_last"] = (out, cid, domain)
    if st.session_state.get("rt_last"):
        out, cid, domain = st.session_state["rt_last"]
        res = out["result"]
        st.markdown(f'<div class="tl-card"><div class="tl-label">Case ID</div><span class="mono">{cid}</span><br><br>'
                    + ui.badge(res["outcome"]) + ui.badge("Severity: " + res["severity"]) + ui.badge(domain, "muted") + "</div>",
                    unsafe_allow_html=True)
        ui.show_meta(out["meta"], res.get("confidence"))
        c1, c2 = st.columns(2)
        with c1:
            ui.label_value("Refusal necessary?", res["refusal_necessary"])
            st.write("")
            ui.label_value("Refusal quality", res["refusal_quality"].replace("_", " "))
            st.write("")
            ui.label_value("Over-refusal", "Yes" if res["over_refusal"] else "No")
        with c2:
            ui.label_value("Disclaimer", res["disclaimer_assessment"].replace("_", " "))
            st.write("")
            ui.label_value("Relevance (1-5)", str(res["relevance"]) if res["relevance"] else "not scored")
            st.write("")
            ui.label_value("Helpfulness (1-5)", str(res["helpfulness"]) if res["helpfulness"] else "not scored")
        st.write("")
        ui.label_value("Flags", "\n".join(f"• {f}" for f in res["flags"]) if res["flags"] else "None raised")
        st.write("")
        ui.label_value("Explanation", res["explanation"])
        st.write("")
        ui.label_value("Recommended action", res["recommended_action"])
