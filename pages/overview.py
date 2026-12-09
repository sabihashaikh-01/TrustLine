from html import escape
import plotly.express as px
import streamlit as st
from database import database as db
from modules import analytics as an
from modules.ai_engine import ProviderManager
from utils import ui


def _provider_health():
    mgr = ProviderManager()
    cfg = mgr.configured()
    ev = db.provider_events_df()
    st.markdown("#### AI provider status")
    st.caption("Configured = an API key is present. Call results are real outcomes logged from evaluations; nothing is simulated.")
    cols = st.columns(len(cfg))
    for col, (name, ok) in zip(cols, cfg.items()):
        sub = ev[ev["provider"] == name] if not ev.empty else ev
        if not ok:
            body = ui.badge("Not configured", "muted")
        elif sub.empty:
            body = ui.badge("Configured", "ok") + '<div class="tl-label">No calls yet</div>'
        else:
            last = sub.iloc[-1]
            succ = int(sub["success"].sum())
            body = (ui.badge("Last call OK" if last["success"] else "Last call failed", "ok" if last["success"] else "danger")
                    + f'<div class="tl-label">{succ}/{len(sub)} calls succeeded</div>')
            if not last["success"] and last["error"]:
                body += f'<div class="tl-label">Last error</div><span class="mono">{escape(str(last["error"]))}</span>'
        col.markdown(f'<div class="tl-card"><div class="tl-label">{name.title()}</div>{body}</div>', unsafe_allow_html=True)
    if not mgr.any_configured():
        ui.note("No provider configured: Trustline runs in local rule-based mode.", "warn")
    elif st.button("Test AI providers now"):
        with st.spinner("Calling each provider…"):
            res = mgr.test_each()
        for name, r in res.items():
            if r["ok"]:
                st.success(f"{name.title()} works (model: {r['model']}).")
            elif r["configured"]:
                st.error(f"{name.title()} failed: {r['error']}")
            else:
                st.info(f"{name.title()}: {r['error']}.")
        st.caption("Each test is a real API call and is counted in the status above after refresh.")


def render():
    ui.page_header("Overview", "Real-time summary of evaluations, reviews, and AI provider status from your local database.", "Trustline · Command center")
    s, df = db.stats(), db.all_evaluations()
    ui.kpis([("Total evaluations", s["total"], "all modules", ""), ("Flagged cases", s["flagged"], "not Allow/Pass", "warn" if s["flagged"] else ""),
             ("High severity", s["high"], "flagged only", "danger" if s["high"] else ""), ("Pending reviews", s["pending"], "awaiting human", "warn" if s["pending"] else ""),
             ("Confirmed", s["confirmed"], "AI decision upheld", "ok"), ("Escalated", s["escalated"], "sent up", "")])
    _provider_health()
    if df.empty:
        ui.empty_state("No evaluations yet", "Open Content Moderation Lab to evaluate text, or load demonstration cases from Policy Review.")
        return
    c1, c2 = st.columns(2)
    cc = an.category_counts(df)
    with c1:
        if cc.empty:
            ui.empty_state("No flagged categories", "Nothing has been flagged yet.")
        else:
            st.plotly_chart(ui.style_fig(px.bar(cc, x="count", y="category", orientation="h", title="Category distribution")), use_container_width=True)
    with c2:
        sv = df["severity"].value_counts().rename_axis("severity").reset_index(name="count")
        st.plotly_chart(ui.style_fig(px.pie(sv, names="severity", values="count", hole=0.55, title="Severity distribution",
                                            color="severity", color_discrete_map={"Low": "#79CDB0", "Medium": "#E6BD78", "High": "#DF8585"})), use_container_width=True)
    st.plotly_chart(ui.style_fig(px.line(an.eval_trend(df), x="day", y=["evaluations", "flagged"], markers=True, title="Evaluation trend (UTC days)")), use_container_width=True)
    st.markdown("#### Recent activity")
    st.dataframe(ui.fmt_df(df.sort_values("created_utc", ascending=False).head(10),
                           ["case_id", "created_utc", "module", "ai_decision", "severity", "review_status", "provider"]),
                 use_container_width=True, hide_index=True)
