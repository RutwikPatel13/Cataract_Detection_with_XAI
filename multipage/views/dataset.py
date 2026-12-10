import streamlit as st

import ui

with st.container(key="prose"):
    st.title("Dataset")
    ui.lede("About 4,000 retinal images across four classes: normal, cataract, "
            "diabetic retinopathy and glaucoma, with roughly 1,000 images each.")

    st.markdown(
        "The images come from several public sources, including IDRiD, Ocular Recognition "
        "and HRF. The full set is available on Kaggle as "
        "[Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification).")

    st.subheader("What is a fundus image?")
    st.markdown(
        "Fundus imaging uses reflected light to form a two-dimensional picture of the "
        "retina, the thin, semi-transparent layers of tissue lining the inside of the eye. "
        "The optic disc, blood vessels and macula are all visible. A cataract clouds the "
        "lens in front of the retina, so fundus photos of eyes with cataract tend to look "
        "hazy and washed out.")

    st.page_link("views/screening.py", label="Try a sample image", icon=":material/visibility:")
