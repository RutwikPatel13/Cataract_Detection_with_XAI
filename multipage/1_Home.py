"""App entry point: page config, shared styling and navigation.

Run from the repository root:  streamlit run multipage/1_Home.py
"""
from pathlib import Path

import streamlit as st

import ui

st.set_page_config(
    page_title="Cataract screening with explainable AI",
    page_icon="👁️",
    layout="wide")

ui.apply_theme()
st.logo(str(Path(__file__).parent / "logo.svg"), size="large")

pages = [
    st.Page("views/screening.py", title="Screening", icon=":material/visibility:", default=True),
    st.Page("views/about.py", title="About", icon=":material/info:"),
    st.Page("views/model.py", title="The model", icon=":material/account_tree:"),
    st.Page("views/explainability.py", title="Explainability", icon=":material/lightbulb:"),
    st.Page("views/dataset.py", title="Dataset", icon=":material/photo_library:"),
]

st.navigation(pages, position="top").run()
