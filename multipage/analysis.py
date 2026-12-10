"""Model loading, prediction and Grad-CAM heatmaps for the screening page.

Results are cached per image, so moving a slider or switching heatmap method
doesn't re-run the networks.
"""
import io
import threading
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

IMG_SIZE = 224
THRESHOLD = 0.5
MODEL_PATH = Path(__file__).parent / "pages" / "cataract_vgg19_model.h5"
MODEL_DRIVE_ID = "1i_0mLAkRwUojQA-YOuPz52c1JP-9kiVw"
METHODS = ("Grad-CAM", "Grad-CAM++")
COLORMAP = cv2.COLORMAP_VIRIDIS

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Grad-CAM stores gradients on the (shared, cached) CAM objects, so concurrent
# sessions must not run it at the same time.
_cam_lock = threading.Lock()


class GradCAM:
    def __init__(self, arch, target_layer):
        self.model_arch = arch
        self.gradients = dict()
        self.activations = dict()

        def backward_hook(module, grad_input, grad_output):
            self.gradients['value'] = grad_output[0]

        def forward_hook(module, input, output):
            self.activations['value'] = output

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def forward(self, input, class_idx=None, retain_graph=False):
        b, c, h, w = input.size()

        logit = self.model_arch(input)
        if class_idx is None:
            score = logit[:, logit.max(1)[-1]].squeeze()
        else:
            score = logit[:, class_idx].squeeze()

        self.model_arch.zero_grad()
        score.backward(retain_graph=retain_graph)
        gradients = self.gradients['value']
        activations = self.activations['value']
        b, k, u, v = gradients.size()

        alpha = gradients.view(b, k, -1).mean(2)
        weights = alpha.view(b, k, 1, 1)

        saliency_map = (weights * activations).sum(1, keepdim=True)
        saliency_map = F.relu(saliency_map)
        saliency_map = F.interpolate(saliency_map, size=(h, w), mode='bilinear', align_corners=False)
        saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
        saliency_map = (saliency_map - saliency_map_min).div(saliency_map_max - saliency_map_min).data

        return saliency_map, logit

    def __call__(self, input, class_idx=None, retain_graph=False):
        return self.forward(input, class_idx, retain_graph)


class GradCAMpp(GradCAM):

    def forward(self, input, class_idx=None, retain_graph=False):
        b, c, h, w = input.size()

        logit = self.model_arch(input)
        if class_idx is None:
            score = logit[:, logit.max(1)[-1]].squeeze()
        else:
            score = logit[:, class_idx].squeeze()

        self.model_arch.zero_grad()
        score.backward(retain_graph=retain_graph)
        gradients = self.gradients['value']  # dS/dA
        activations = self.activations['value']  # A
        b, k, u, v = gradients.size()

        alpha_num = gradients.pow(2)
        alpha_denom = gradients.pow(2).mul(2) + \
            activations.mul(gradients.pow(3)).view(b, k, u * v).sum(-1, keepdim=True).view(b, k, 1, 1)
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom))

        alpha = alpha_num.div(alpha_denom + 1e-7)
        # ReLU(dY/dA) == ReLU(exp(S)*dS/dA))
        positive_gradients = F.relu(score.exp() * gradients)
        weights = (alpha * positive_gradients).view(b, k, u * v).sum(-1).view(b, k, 1, 1)

        saliency_map = (weights * activations).sum(1, keepdim=True)
        saliency_map = F.relu(saliency_map)
        saliency_map = F.interpolate(saliency_map, size=(h, w), mode='bilinear', align_corners=False)
        saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
        saliency_map = (saliency_map - saliency_map_min).div(saliency_map_max - saliency_map_min).data

        return saliency_map, logit


@st.cache_resource(show_spinner=False)
def load_classifier():
    from tensorflow import keras

    if not MODEL_PATH.exists():
        import gdown
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(f"https://drive.google.com/uc?id={MODEL_DRIVE_ID}", str(MODEL_PATH), quiet=True)
        if not MODEL_PATH.exists():
            raise RuntimeError("the model file couldn't be downloaded from Google Drive")
    return keras.models.load_model(MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_cam_models():
    import torchvision.models as models

    # Frozen weights: Grad-CAM needs gradients w.r.t. activations only, and
    # weight gradients for VGG-16 would hold another ~550 MB per process.
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).eval().requires_grad_(False)
    target_layer = vgg.features[29]
    return {"Grad-CAM": GradCAM(vgg, target_layer), "Grad-CAM++": GradCAMpp(vgg, target_layer)}


def open_rgb(image_bytes):
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def predict(image_bytes):
    """Cataract probability from the VGG-19 classifier (sigmoid output)."""
    from tensorflow.keras.applications.vgg19 import preprocess_input

    # Same as keras load_img(target_size=...): RGB, nearest-neighbour resize.
    img = open_rgb(image_bytes).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    x = preprocess_input(np.array(img, dtype="float32")[None])
    return float(load_classifier().predict(x, verbose=0)[0][0])


def heatmaps(image_bytes):
    """Grad-CAM and Grad-CAM++ masks as 224x224 float arrays in [0, 1]."""
    img = np.array(open_rgb(image_bytes))
    torch_img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div(255)
    torch_img = F.interpolate(torch_img, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    normed = ((torch_img - mean) / std).requires_grad_(True)

    masks = {}
    with _cam_lock:
        for name, cam in load_cam_models().items():
            mask, _ = cam(normed)
            masks[name] = np.nan_to_num(mask.squeeze().cpu().numpy())
    return masks


@st.cache_data(show_spinner=False, max_entries=64)
def analyze(image_bytes):
    return {"score": predict(image_bytes), "masks": heatmaps(image_bytes)}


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
