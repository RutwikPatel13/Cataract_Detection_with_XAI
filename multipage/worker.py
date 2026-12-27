"""The networks: prediction and Grad-CAM heatmaps, in a process of their own.

analysis.py starts this file when a photo needs analysing. Loaded, the two
networks and their libraries hold over 1 GB, and Python can't unload a library,
so ending the process is the only way to give all of that back. It quits by
itself once no photo has arrived for a while.
"""
import functools
import io
import os
import pickle
import select
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG_SIZE = 224
MODEL_PATH = Path(__file__).parent / "pages" / "cataract_vgg19_model.h5"
MODEL_DRIVE_ID = "1i_0mLAkRwUojQA-YOuPz52c1JP-9kiVw"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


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


@functools.cache
def load_classifier():
    from tensorflow import keras

    if not MODEL_PATH.exists():
        import gdown
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(f"https://drive.google.com/uc?id={MODEL_DRIVE_ID}", str(MODEL_PATH), quiet=True)
        if not MODEL_PATH.exists():
            raise RuntimeError("the model file couldn't be downloaded from Google Drive")
    return keras.models.load_model(MODEL_PATH)


@functools.cache
def load_cam_models():
    import torchvision.models as models

    # Frozen weights: Grad-CAM needs gradients w.r.t. activations only, and
    # weight gradients for VGG-16 would hold another ~550 MB per process.
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).eval().requires_grad_(False)
    target_layer = vgg.features[29]
    # Same names as METHODS in analysis.py.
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
    for name, cam in load_cam_models().items():
        mask, _ = cam(normed)
        masks[name] = np.nan_to_num(mask.squeeze().cpu().numpy())
    return masks


def analyze(image_bytes, begin):
    """Run both networks, calling begin(step) as each stage starts (see STEPS in analysis.py)."""
    if not load_classifier.cache_info().currsize:
        begin("classifier")
        load_classifier()
    begin("score")
    score = predict(image_bytes)
    if not load_cam_models.cache_info().currsize:
        begin("heatmap_model")
        load_cam_models()
    begin("heatmaps")
    return {"score": score, "masks": heatmaps(image_bytes)}


def main(idle_seconds):
    """Photos come in on stdin, (kind, value) replies go out on stdout, all pickled."""
    # Keep the reply pipe to ourselves: anything a library prints goes to the log.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def reply(kind, value):
        pickle.dump((kind, value), replies)
        replies.flush()

    while select.select([sys.stdin.buffer], [], [], idle_seconds)[0]:
        try:
            image_bytes = pickle.load(sys.stdin.buffer)
        except EOFError:
            return  # the app itself has stopped
        try:
            reply("result", analyze(image_bytes, lambda step: reply("step", step)))
        except Exception as e:
            reply("error", str(e))
    print(f"No photo for {idle_seconds:g} s: unloading the models.", file=sys.stderr)


if __name__ == "__main__":
    main(float(sys.argv[1]))
