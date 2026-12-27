# The app as the Mac mini runs it (linux/amd64). Both networks' weights are
# baked in, so the container never reaches Google Drive or PyTorch's CDN at
# runtime.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch
WORKDIR /app
COPY requirements.txt .
# CPU-only torch first; the default index would bring ~2 GB of CUDA libraries.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements.txt

FROM base AS weights
# Same file as MODEL_DRIVE_ID in multipage/analysis.py.
ARG MODEL_DRIVE_ID=1i_0mLAkRwUojQA-YOuPz52c1JP-9kiVw
RUN mkdir -p /weights \
 && python -c "import gdown; gdown.download(id='${MODEL_DRIVE_ID}', output='/weights/cataract_vgg19_model.h5', quiet=True)" \
 && test -s /weights/cataract_vgg19_model.h5
# The ImageNet VGG-16 the Grad-CAM heatmaps run on, into $TORCH_HOME.
RUN python -c "import torchvision.models as m; m.vgg16(weights=m.VGG16_Weights.IMAGENET1K_V1)"
# Both downloaders save with mode 600; the app runs as a non-root user.
RUN chmod -R a+rX /weights /opt/torch

FROM base
RUN useradd --create-home --uid 10001 app
# Streamlit's own index.html says "Streamlit" until the app's JavaScript sets the
# real title, so link previews and search engines only ever see that. The grep
# fails the build if a new Streamlit version changes the line.
RUN page="$(python -c 'import pathlib, streamlit; print(pathlib.Path(streamlit.__file__).parent / "static/index.html")')" \
 && sed -i 's|<title>Streamlit</title>|<title>Cataract screening with explainable AI</title><meta name="description" content="Upload a retina photo to see a cataract likelihood and heatmaps of where the network looked. A research demo, not a diagnosis." />|' "$page" \
 && grep -q '<title>Cataract screening' "$page"
COPY --from=weights /opt/torch /opt/torch
COPY --from=weights /weights/cataract_vgg19_model.h5 multipage/pages/cataract_vgg19_model.h5
COPY .streamlit/config.toml .streamlit/config.toml
COPY vgg19.jpg ./
COPY test_images/ test_images/
COPY multipage/ multipage/
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"
CMD ["streamlit", "run", "multipage/1_Home.py", \
     "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true", \
     "--browser.gatherUsageStats", "false"]
