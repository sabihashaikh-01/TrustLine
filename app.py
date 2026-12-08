"""Trustline — Trust & Safety Intelligence Platform. Run: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Trustline", page_icon=":material/shield:", layout="wide", initial_sidebar_state="expanded")

import config
from database import database as db
from utils import ui
from pages import overview, moderation, response_tester, bias_fairness, policy_review, analytics

db.init_db()
ui.inject_css()

pages = [
    st.Page(overview.render, title="Overview", icon=":material/space_dashboard:", url_path="overview", default=True),
    st.Page(moderation.render, title="Content Moderation", icon=":material/policy:", url_path="moderation"),
    st.Page(response_tester.render, title="Response Tester", icon=":material/fact_check:", url_path="response-tester"),
    st.Page(bias_fairness.render, title="Bias & Fairness", icon=":material/balance:", url_path="bias-fairness"),
    st.Page(policy_review.render, title="Policy Review", icon=":material/folder_managed:", url_path="policy-review"),
    st.Page(analytics.render, title="Analytics & Reports", icon=":material/monitoring:", url_path="analytics"),
]
nav = st.navigation(pages)
with st.sidebar:
    ui.brand()
    st.caption(config.TAGLINE)
nav.run()
