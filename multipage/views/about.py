import streamlit as st

import ui

with st.container(key="prose"):
    st.title("About the project")
    ui.lede("An automated cataract check for fundus photographs, with heatmaps that show "
            "which parts of the image the network responded to.")

    st.subheader("Why it matters")
    st.markdown(
        "Cataract is one of the leading causes of visual impairment and blindness worldwide. "
        "Late-stage eye disorders cause significant, sometimes permanent, loss of visual "
        "acuity, and getting to a clinic is hard for many patients, especially older people. "
        "Detecting cataract early and guiding patients to the right diagnosis could "
        "substantially reduce vision loss.")

    st.subheader("What we built")
    st.markdown(
        "A convolutional neural network (VGG-19) classifies a fundus photograph as showing "
        "a cataract or not. Explainable-AI heatmaps (Grad-CAM and Grad-CAM++) sit alongside "
        "each result so a reviewer can see which regions of the image stood out. The aim is "
        "to save ophthalmologists screening time, not to replace their judgement.")

    st.subheader("Credits")
    st.markdown(
        "- Rutwik Patel\n"
        "- Prof. Harshal Dalvi\n"
        "- Sanchit Hegde\n"
        "- Harsh Shah")

    st.page_link("views/screening.py", label="Try the screening tool", icon=":material/visibility:")
