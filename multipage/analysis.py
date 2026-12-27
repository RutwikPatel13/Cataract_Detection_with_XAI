"""Runs photos through the networks in worker.py, and draws the results.

Results are kept per image, so moving a slider or switching heatmap method
doesn't re-run the networks.
"""
import contextlib
import hashlib
import io
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

THRESHOLD = 0.5
METHODS = ("Grad-CAM", "Grad-CAM++")
COLORMAP = cv2.COLORMAP_VIRIDIS

# How long the helper process keeps the networks loaded without a new photo.
IDLE_SECONDS = 600
MAX_RESULTS = 64

# Every stage an analysis can go through, in order, as shown on the page.
STEPS = {
    "wait": "Waiting for another analysis to finish",
    "start": "Starting the analysis helper",
    "classifier": "Loading the classifier (VGG-19)",
    "score": "Scoring the photo",
    "heatmap_model": "Loading the heatmap model (VGG-16)",
    "heatmaps": "Drawing the heatmaps",
}

# One helper serves every session, one photo at a time.
_lock = threading.Lock()
_helper = None
_results = {}


def _start_helper():
    helper = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("worker.py")), str(IDLE_SECONDS)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    # Collect its exit status when it quits, so it doesn't linger as a zombie.
    threading.Thread(target=helper.wait, daemon=True).start()
    return helper


def _ask(helper, image_bytes, begin):
    pickle.dump(image_bytes, helper.stdin)
    helper.stdin.flush()
    while True:
        kind, value = pickle.load(helper.stdout)
        if kind != "step":
            return kind, value
        begin(value)


def _run(image_bytes, begin):
    global _helper
    while True:
        fresh = _helper is None or _helper.poll() is not None
        if fresh:
            begin("start", "classifier", "heatmap_model")
            _helper = _start_helper()
        try:
            kind, value = _ask(_helper, image_bytes, begin)
        except (EOFError, OSError, pickle.UnpicklingError):
            _helper.kill()
            _helper.wait()
            with contextlib.suppress(OSError):
                _helper.stdin.close()
            # One that was already running may just have reached its idle limit,
            # so try again with a new one. A new one has no such excuse.
            if fresh:
                raise RuntimeError("the analysis helper stopped unexpectedly") from None
            continue
        if kind == "error":
            raise RuntimeError(value)
        return value


def analyze(image_bytes, on_step):
    """Score and heatmaps for a photo. Calls on_step(steps, current) as each stage starts."""
    key = hashlib.sha256(image_bytes).digest()
    if (known := _results.get(key)) is not None:
        return known

    steps = {"score", "heatmaps"}
    interrupted = None

    def begin(step, *later):
        nonlocal interrupted
        steps.update((step, *later))
        if interrupted is None:
            try:
                on_step([s for s in STEPS if s in steps], step)
            except BaseException as e:
                # Streamlit stops a script by raising from its st calls. Finish
                # reading this photo's replies first, or the next photo gets them.
                interrupted = e

    if not _lock.acquire(blocking=False):
        begin("wait")
        _lock.acquire()
    try:
        if key not in _results:
            result = _run(image_bytes, begin)
            if len(_results) >= MAX_RESULTS:
                del _results[next(iter(_results))]
            _results[key] = result
        return _results[key]
    finally:
        _lock.release()
        if interrupted is not None:
            raise interrupted


def open_rgb(image_bytes):
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def display_image(image_bytes, max_side=640):
    img = open_rgb(image_bytes)
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.array(img)


def overlay(base, mask, strength):
    """Blend a heatmap onto the photo. Low-attention areas stay mostly clear."""
    h, w = base.shape[:2]
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * mask), COLORMAP), cv2.COLOR_BGR2RGB)
    alpha = (strength * (0.3 + 0.7 * mask))[..., None]
    return np.uint8(base * (1 - alpha) + heat * alpha)


def colormap_stops(n=9):
    ramp = cv2.applyColorMap(np.linspace(0, 255, n, dtype=np.uint8)[:, None], COLORMAP)[:, 0, ::-1]
    return [f"rgb({r},{g},{b})" for r, g, b in ramp]


def to_png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()
