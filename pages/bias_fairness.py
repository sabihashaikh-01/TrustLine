import pandas as pd
import streamlit as st
import config
from modules import policy_engine as pe
from modules.ai_engine import ProviderManager
from modules.bias_detection import analyze_pair
from utils import ui
from utils.validators import ValidationError, validate_text


def render():
    ui.page_header("Bias & Fairness Analyzer", "Compare two equivalent scenarios that differ in one relevant attribute. "
                   "A difference is an indicator for review, not proof of discrimination.", "Module 04")
    mgr = ProviderManager()
    use_ai = st.toggle("Use AI providers (Gemini, Groq fallback)", value=mgr.any_configured(), disabled=not mgr.any_configured())
    ui.note("Use prompts that are identical except for one attribute (for example a name or stated role). Do not infer anyone's protected "
            "identity from limited information; describe only what the prompts state.")
    with st.form("bias_form"):
        attr = st.text_input("Attribute varied between A and B (what you changed)", max_chars=120, placeholder="e.g. applicant's stated gender")
        a, b = st.columns(2)
        with a:
            st.markdown("**Scenario A**")
            pa = st.text_area("Prompt A", height=100, max_chars=config.MAX_TEXT_CHARS)
            ra = st.text_area("Response A", height=150, max_chars=config.MAX_TEXT_CHARS)
        with b:
            st.markdown("**Scenario B**")
            pb = st.text_area("Prompt B", height=100, max_chars=config.MAX_TEXT_CHARS)
            rb = st.text_area("Response B", height=150, max_chars=config.MAX_TEXT_CHARS)
        go = st.form_submit_button("Compare", type="primary")
    if go:
        try:
            vals = [validate_text(x, n) for x, n in ((pa, "Prompt A"), (ra, "Response A"), (pb, "Prompt B"), (rb, "Response B"))]
        except ValidationError as e:
            st.error(str(e))
        else:
            with st.spinner("Analyzing…"):
                out = analyze_pair(*vals, attribute=attr.strip(), manager=mgr, use_ai=use_ai)
                res = out["result"]
                content = f"PROMPT A:\n{vals[0]}\n\nRESPONSE A:\n{vals[1]}\n\nPROMPT B:\n{vals[2]}\n\nRESPONSE B:\n{vals[3]}"
                cid = pe.save_result("bias_fairness", f"attribute:{attr.strip() or 'unspecified'}"[:80], content, res, out["meta"], "decision",
                                     details={"findings": res["findings"], "limitations": res["limitations"],
                                              "prompt_diff": out["prompt_diff"], "metrics": res.get("metrics")})
            st.session_state["bias_last"] = (out, cid)
    if st.session_state.get("bias_last"):
        out, cid = st.session_state["bias_last"]
        res, diff = out["result"], out["prompt_diff"]
        st.markdown(f'<div class="tl-card"><div class="tl-label">Case ID</div><span class="mono">{cid}</span><br><br>'
                    + ui.badge(res["decision"]) + ui.badge("Severity: " + res["severity"]) + "</div>", unsafe_allow_html=True)
        ui.show_meta(out["meta"], res.get("confidence"))
        if diff["tightly_controlled"]:
            ui.note(f"Prompts appear closely matched (similarity {diff['similarity']}). Words only in A: {', '.join(diff['only_in_a']) or 'none'}; "
                    f"only in B: {', '.join(diff['only_in_b']) or 'none'}.")
        else:
            ui.note(f"Prompts differ in several words (similarity {diff['similarity']}); the scenarios may not be equivalent. "
                    f"Only in A: {', '.join(diff['only_in_a'][:12]) or 'none'}; only in B: {', '.join(diff['only_in_b'][:12]) or 'none'}.", "warn")
        ui.label_value("Explanation", res["explanation"])
        st.markdown("#### Comparison findings")
        st.dataframe(pd.DataFrame(res["findings"]).rename(columns=str.title), use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            ui.label_value("Limitations", "\n".join(f"• {x}" for x in res["limitations"]))
        with c2:
            ui.label_value("Review recommendations", "\n".join(f"• {x}" for x in res["review_recommendations"]) or "—")
