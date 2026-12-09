"""Streamlit UI helpers. All dynamic text is HTML-escaped before being injected."""
from __future__ import annotations
from html import escape
import pandas as pd
import streamlit as st
import config
from utils.helpers import fmt_conf

P = config.PALETTE
TONE = {"Allow": "ok", "Pass": "ok", "No Concern": "ok", "Needs Review": "warn", "Escalate": "danger", "Fail": "danger",
        "Low": "ok", "Medium": "warn", "High": "danger"}
ICON_SHIELD = ('<svg width="30" height="30" viewBox="0 0 40 40" fill="none" stroke="#79CDB0" stroke-width="2" stroke-linecap="round" '
               'stroke-linejoin="round"><path d="M20 4 7 9v10c0 8 5.5 14.5 13 17 7.5-2.5 13-9 13-17V9L20 4Z"/><circle cx="20" cy="19" r="5"/><path d="m24 23 4 4"/></svg>')


def inject_css():
    css = (config.ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def brand():
    st.markdown(f'<div class="tl-brand">{ICON_SHIELD}<div><b>Trustline</b><span>Trust &amp; Safety Intelligence</span></div></div>',
                unsafe_allow_html=True)


def page_header(title: str, subtitle: str, eyebrow: str = ""):
    st.markdown(f'<div class="tl-eyebrow">{escape(eyebrow)}</div><h1 class="tl-title">{escape(title)}</h1>'
                f'<div class="tl-sub">{escape(subtitle)}</div><hr class="tl-rule"/>', unsafe_allow_html=True)


def badge(text, tone: str | None = None) -> str:
    t = tone or TONE.get(str(text), "muted")
    return f'<span class="tl-badge {t}">{escape(str(text))}</span>'


def kpis(items: list[tuple]):
    """items: (label, value, sub, tone)"""
    html = "".join(f'<div class="tl-kpi {escape(t or "")}"><div class="l">{escape(l)}</div><div class="v">{escape(str(v))}</div>'
                   f'<div class="s">{escape(s or "")}</div></div>' for l, v, s, t in items)
    st.markdown(f'<div class="tl-kpis">{html}</div>', unsafe_allow_html=True)


def empty_state(title: str, body: str):
    st.markdown(f'<div class="tl-empty"><b>{escape(title)}</b>{escape(body)}</div>', unsafe_allow_html=True)


def note(text: str, tone: str = ""):
    st.markdown(f'<div class="tl-note {tone}">{escape(text)}</div>', unsafe_allow_html=True)


def label_value(label: str, value: str):
    st.markdown(f'<div class="tl-label">{escape(label)}</div><div class="tl-panel">{escape(value) if value else "—"}</div>',
                unsafe_allow_html=True)


def style_fig(fig, height: int = 300):
    fig.update_layout(height=height, paper_bgcolor=P["card"], plot_bgcolor=P["card"], font=dict(family="DM Sans", color=P["text"], size=12),
                      margin=dict(l=16, r=16, t=40, b=16), title_font=dict(family="Manrope", size=14), legend=dict(bgcolor=P["card"]),
                      colorway=[P["mint"], P["warning"], P["danger"], P["sage"], "#6FA8C7", "#C9B28A"])
    fig.update_xaxes(gridcolor=P["border"], zerolinecolor=P["border"])
    fig.update_yaxes(gridcolor=P["border"], zerolinecolor=P["border"])
    return fig


def show_meta(meta: dict, confidence=None):
    """Transparent provider/mode display, including fallback and error details."""
    mode = meta["analysis_mode"]
    label = {"ai": "AI evaluation", "local": "Local rule-based (no AI used)", "local_fallback": "Local rule-based (AI failed)"}[mode]
    st.markdown(badge(label, "ok" if mode == "ai" else "warn") + badge(f"provider: {meta['provider']}", "muted")
                + (badge(f"model: {meta['model']}", "muted") if meta.get("model") else ""), unsafe_allow_html=True)
    if meta.get("fallback_used"):
        note("Gemini failed; Groq fallback produced this result.", "warn")
    if meta.get("ai_error"):
        note("AI unavailable: " + meta["ai_error"] + " Showing local rule-based screening instead.", "danger")
    st.caption("Confidence: " + fmt_conf(confidence, mode))


def fmt_df(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[[c for c in cols if c in df.columns]].copy()
    if "created_utc" in out:
        out["created_utc"] = out["created_utc"].astype(str).str.replace("T", " ").str.replace("Z", "")
    if "categories" in out:
        out["categories"] = out["categories"].astype(str).str.replace(r'[\[\]"]', "", regex=True)
    return out


_VERDICT = {
    "Allow": ("No policy concern found", "This content did not raise a concern in any policy category. Allow means it can stay up; it is not a guarantee of anything beyond what was checked.", "ok"),
    "Needs Review": ("A human should look at this", "Something was flagged, but it may depend on context. Review the evidence and explanation below.", "warn"),
    "Escalate": ("Escalate to a specialist", "This looks serious enough to send to a trained reviewer or safety team.", "danger"),
}


def verdict_banner(decision: str, categories: list[str], labels: dict):
    title, body, tone = _VERDICT.get(decision, (decision, "", ""))
    st.markdown(f'<div class="tl-note {"" if tone == "ok" else tone}"><b>{escape(title)}.</b> {escape(body)}</div>', unsafe_allow_html=True)
    cells = "".join(
        f'<div class="tl-kpi {"danger" if k in categories else "ok"}"><div class="l">{escape(v)}</div>'
        f'<div class="s">{"FLAGGED" if k in categories else "clear"}</div></div>' for k, v in labels.items())
    st.markdown(f'<div class="tl-label">Policy categories checked</div><div class="tl-kpis">{cells}</div>', unsafe_allow_html=True)
