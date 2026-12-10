import streamlit as st

import ui

with st.container(key="prose"):
    st.title("Explainability")
    ui.lede("Explainable AI (XAI) is a set of methods that help people understand, and "
            "decide whether to trust, what a machine-learning model outputs.")

    st.subheader("Why a black box isn't enough")
    st.markdown(
        "Deep networks learn directly from data, and the calculation that turns an image "
        "into a prediction is too large to follow by hand. Even the engineers who built a "
        "model often can't say exactly how it reached a given result. In medicine that "
        "matters: a clinician needs to know whether a prediction rests on the right "
        "evidence before acting on it.")

    st.markdown(
        "Explainability helps developers check that a system works as intended, can be "
        "required to meet regulatory standards, and lets the people affected by a decision "
        "question or challenge it. It's also how an organisation builds a responsible, "
        "trustworthy approach to AI.")

    st.subheader("Grad-CAM and Grad-CAM++")
    st.markdown(
        "Both methods look at the last convolutional layer of the network and ask how much "
        "each feature map contributed to the output. They combine the maps into a single "
        "heatmap over the original image.\n\n"
        "- **Grad-CAM** weights each feature map by its average gradient.\n"
        "- **Grad-CAM++** weights individual positions within each map, which usually "
        "localises regions more tightly and handles several separate regions better.")

    st.subheader("Reading a heatmap")
    st.markdown(
        "Bright areas are where the network's response was strongest. A heatmap shows where "
        "a network looked, not what it concluded there, so use it to guide a closer look "
        "rather than as proof.")

    st.page_link("views/screening.py", label="See heatmaps on a sample", icon=":material/visibility:")
