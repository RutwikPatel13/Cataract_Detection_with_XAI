from pathlib import Path

import streamlit as st

import ui

FIGURE = Path(__file__).resolve().parents[2] / "vgg19.jpg"

with st.container(key="prose-intro"):
    st.title("The model: VGG-19")
    ui.lede("A 19-layer convolutional network, pre-trained on ImageNet and fine-tuned "
            "here to tell cataract from normal fundus photographs.")

    st.markdown(
        "ImageNet is a database of over 14 million images arranged in the WordNet "
        "hierarchy. VGG-19 was trained on more than a million of them to sort images into "
        "1,000 everyday categories, from keyboards to animals. Along the way it learned "
        "general-purpose visual features, which is why it transfers well to medical images.")

with st.container(key="figure"):
    st.image(str(FIGURE), caption="VGG-19 architecture", width="stretch")

with st.container(key="prose-body"):
    st.subheader("How it's built")
    st.markdown(
        "**Input.** A 224 × 224 pixel colour image.\n\n"
        "**Convolutional layers.** Each uses a small 3 × 3 receptive field, the smallest "
        "size that still captures up/down and left/right, followed by a ReLU activation, "
        "which passes positive values through and sets negative values to zero. The stride "
        "is fixed at one pixel so spatial resolution is preserved after each convolution.\n\n"
        "**Fully connected layers.** The original network ends in three: two with 4,096 "
        "nodes each and a final layer with 1,000 nodes, one per ImageNet class. For this "
        "project the output is a single score between 0 and 1, and scores above 0.5 are "
        "read as cataract.")
