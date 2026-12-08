import pandas as pd
import plotly.express as px
import streamlit as st
from database import database as db
from modules import analytics as an
from modules.ai_engine import ProviderManager
from modules.report_generator import build_pdf, cases_csv
from utils import ui


def _bar(df, x, y, title, color=None, horizontal=False):
    fig = px.bar(df, x=y if horizontal else x, y=x if horizontal else y, color=color, title=title, orientation="h" if horizontal else "v")
    st.plotly_chart(ui.style_fig(fig), use_container_width=True)


def _benchmark():
    st.markdown("### Synthetic benchmark")
    ui.note("These numbers come from an author-labelled synthetic dataset (data/evaluation_dataset.csv). They describe how the moderation logic "
            "behaves on that dataset only and are NOT real-world performance. The rules and dataset were written by the same author, so results are optimistic.", "warn")
    mgr = ProviderManager()
    c1, c2 = st.columns(2)
    use_ai = c1.checkbox("Include AI providers (uses API quota)", value=False, disabled=not mgr.any_configured())
    limit = c2.number_input("Rows to sample (0 = all)", min_value=0, max_value=300, value=0 if not use_ai else 40, step=10)
    if st.button("Run benchmark", type="primary"):
        bar = st.progress(0.0)
        st.session_state["bench"] = an.run_benchmark(mgr if use_ai else None, use_ai, int(limit) or None, bar.progress)
        st.success("Benchmark complete.")
    res = st.session_state.get("bench") or an.load_benchmark()
    if not res:
        ui.empty_state("No benchmark results yet", "Run the benchmark to measure the moderation logic on the labelled synthetic dataset.")
        return
    st.caption(f"Run {res['run_utc']} UTC · mode {res['mode']} · {res['rows']} rows · {res['type']}")
    if res.get("ai_failures"):
        st.warning(f"{res['ai_failures']} AI call(s) failed; those rows used local rules. Mode counts: {res['mode_counts']}")
    ui.kpis([("Accuracy", f"{res['accuracy']:.1%}", "synthetic data", ""), ("Rows", res["rows"], "labelled", "")]
            + [(f"F1 · {k}", f"{v['f1']:.2f}", f"P {v['precision']:.2f} · R {v['recall']:.2f}", "") for k, v in res["per_class"].items()])
    cm = res["confusion_matrix"]
    fig = px.imshow(cm["matrix"], x=["Pred " + l for l in cm["labels"]], y=["True " + l for l in cm["labels"]], text_auto=True,
                    color_continuous_scale=["#192426", "#79CDB0"], title="Confusion matrix (synthetic)")
    st.plotly_chart(ui.style_fig(fig, 340), use_container_width=True)
    b = res["binary_flagged_vs_allow"]
    st.write(f"Flagged-vs-Allow: TP {b['tp']} · FP {b['fp']} · FN {b['fn']} · TN {b['tn']}")
    if res.get("errors_sample"):
        with st.expander("Misclassified examples (first 25)"):
            st.dataframe(pd.DataFrame(res["errors_sample"]), use_container_width=True, hide_index=True)


def render():
    ui.page_header("Analytics & Reports", "Charts are computed from the records in your database. Accuracy metrics appear only for labelled benchmark data.", "Module 06")
    df, stats = db.all_evaluations(), db.stats()
    tab1, tab2, tab3 = st.tabs(["Live analytics", "Synthetic benchmark", "Reports"])
    with tab1:
        if df.empty:
            ui.empty_state("No evaluation records yet", "Run an evaluation or load demonstration cases in Policy Review to populate analytics.")
        else:
            c1, c2 = st.columns(2)
            with c1: _bar(an.decision_counts(df), "ai_decision", "count", "Decision distribution")
            with c2: _bar(an.review_outcomes(df), "review_status", "count", "Review outcomes")
            c3, c4 = st.columns(2)
            with c3:
                cc = an.category_counts(df)
                _bar(cc, "category", "count", "Category distribution", horizontal=True) if not cc.empty else ui.empty_state("No categories", "No flagged categories yet.")
            with c4:
                pu = an.provider_usage(df).assign(label=lambda d: d["provider"] + " / " + d["analysis_mode"])
                _bar(pu, "label", "count", "Provider usage")
            st.plotly_chart(ui.style_fig(px.bar(an.severity_trend(df), x="day", y="count", color="severity", title="Severity trend by day (UTC)")), use_container_width=True)
            t = an.eval_trend(df)
            st.plotly_chart(ui.style_fig(px.line(t, x="day", y=["evaluations", "flagged"], markers=True, title="Evaluation trend")), use_container_width=True)
            ag = an.reviewer_agreement(df)
            if ag:
                st.write(f"Reviewer agreement: {ag['confirmed']} of {ag['reviewed']} reviewed cases confirmed ({ag['agreement_rate']:.0%}). "
                         "This is agreement with human reviewers, not model accuracy.")
            else:
                st.caption("No confirmed/overturned reviews yet, so no reviewer-agreement figure is shown.")
    with tab2:
        _benchmark()
    with tab3:
        st.markdown("Reports use the real contents of the database.")
        c1, c2 = st.columns(2)
        c1.download_button("Download cases (CSV)", cases_csv(df) if not df.empty else b"case_id\n", "trustline_cases_all.csv", "text/csv")
        if st.button("Generate PDF report"):
            st.session_state["pdf"] = build_pdf(df, stats, an.load_benchmark(), an.reviewer_agreement(df))
        if st.session_state.get("pdf"):
            st.download_button("Download PDF report", st.session_state["pdf"], "trustline_report.pdf", "application/pdf")
