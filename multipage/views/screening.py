from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

import analysis
import ui

SAMPLES_DIR = Path(__file__).resolve().parents[2] / "test_images"
SAMPLES = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

state = st.session_state
state.setdefault("source", None)
state.setdefault("uploader_run", 0)


def use_upload():
    file = state.get(f"uploader_{state.uploader_run}")
    if file is not None:
        state.source = {"name": file.name, "bytes": file.getvalue()}


def use_sample(index):
    state.source = {"name": f"Sample {index + 1}", "bytes": SAMPLES[index].read_bytes()}


def start_over():
    state.source = None
    state.uploader_run += 1


def choose_image():
    st.title("Cataract screening")
    ui.lede("Upload a retinal (fundus) photograph. The model estimates how likely it shows "
            "a cataract and highlights the parts of the image the network responded to.")

    upload_col, sample_col = st.columns([1, 1.15], gap="large")
    with upload_col:
        st.subheader("Your photo")
        st.file_uploader(
            "Fundus photograph",
            type=["png", "jpg", "jpeg"],
            key=f"uploader_{state.uploader_run}",
            on_change=use_upload,
            label_visibility="collapsed",
            help="A colour photo of the back of the eye, JPG or PNG, up to 20 MB.")
        st.caption("Your photo is analysed in memory and isn't stored.")

    with sample_col, st.container(key="samples"):
        st.subheader("Or pick a sample")
        for row_start in range(0, len(SAMPLES), 4):
            cols = st.columns(4, gap="small")
            for i, col in zip(range(row_start, row_start + 4), cols):
                if i >= len(SAMPLES):
                    break
                with col, st.container(key=f"sample-{i}"):
                    st.image(str(SAMPLES[i]), width="stretch")
                    st.button(f"Analyse sample {i + 1}", key=f"pick-{i}",
                              on_click=use_sample, args=(i,), width="stretch")

    st.html('<p class="fineprint">For research and teaching. This tool is not a medical '
            'device and can\'t diagnose cataract. See an eye-care professional about any '
            'concern with your sight.</p>')


def show_result(source):
    try:
        base = analysis.display_image(source["bytes"])
    except UnidentifiedImageError:
        st.error(f"{source['name']} isn't a readable image. Upload a JPG or PNG fundus photograph.")
        st.button("Choose another image", on_click=start_over, type="primary")
        return

    try:
        with st.spinner("Analysing the photo. The first run also downloads the model (about 110 MB)."):
            result = analysis.analyze(source["bytes"])
    except Exception as e:
        st.error(f"The analysis failed: {e}. The model downloads from Google Drive on first "
                 "use, so check the connection and try again.")
        st.button("Choose another image", on_click=start_over, type="primary")
        return

    header, action = st.columns([3, 1], vertical_alignment="bottom")
    header.title("Result")
    action.button("Analyse another image", on_click=start_over, width="stretch",
                  icon=":material/arrow_back:")

    with st.container(key="result"):
        view_col, reading_col = st.columns([1.35, 1], gap="large")

    with view_col:
        viewport = st.container(key="viewport")
        method = st.segmented_control(
            "Heatmap", ["Off", *analysis.METHODS], default="Grad-CAM", key="method") or "Off"
        strength = st.slider(
            "Heatmap strength", 10, 100, 65, step=5, format="%d%%",
            disabled=method == "Off", key="strength")
        if method != "Off":
            ui.legend(analysis.colormap_stops())

        shown = base if method == "Off" else analysis.overlay(base, result["masks"][method], strength / 100)
        caption = source["name"] if method == "Off" else f"{source['name']}, {method} at {strength}%"
        viewport.image(shown, width="stretch")
        st.caption(caption)

    with reading_col:
        ui.reading_card(result["score"], analysis.THRESHOLD)
        st.write("")
        stem = Path(source["name"]).stem.replace(" ", "-").lower()
        suffix = "" if method == "Off" else f"-{method.lower().replace('+', 'plus')}"
        st.download_button(
            "Download this view", analysis.to_png(shown),
            file_name=f"{stem}{suffix}.png", mime="image/png",
            icon=":material/download:", width="stretch")

    st.divider()
    with st.expander("Compare Grad-CAM and Grad-CAM++"):
        cols = st.columns(3)
        cols[0].image(base, caption="Original", width="stretch")
        for col, name in zip(cols[1:], analysis.METHODS):
            col.image(analysis.overlay(base, result["masks"][name], 0.65), caption=name, width="stretch")
        st.caption("Grad-CAM weights each feature map by its average gradient. Grad-CAM++ "
                   "weights individual positions, which often gives tighter, more complete regions.")

    with st.expander("How to read the heatmap"):
        st.markdown(
            "- **Yellow and green** mark the regions the network responded to most. "
            "**Purple** marks regions it largely ignored.\n"
            "- A heatmap shows where the network looked, not what it saw there. "
            "Treat it as a prompt for a closer look, not as proof.\n"
            "- The heatmaps come from an ImageNet-trained VGG-16, which stands in for "
            "the classifier. They show what a network of this type attends to in the "
            "photo, rather than tracing the classifier's own decision.")


if state.source is None:
    choose_image()
else:
    show_result(state.source)
