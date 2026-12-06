from pathlib import Path
from functools import lru_cache
import json

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# KONFIGURASI
# ============================================================

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models" / "method3"
)

CHECKPOINT_PATH = MODEL_DIR / "resnet50_best.pth"
THRESHOLD_PATH = MODEL_DIR / "optimal_threshold.json"

IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = {
    0: "Normal",
    1: "High Pressure",
}


# ============================================================
# PREPROCESSING
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# ============================================================
# LOAD THRESHOLD
# ============================================================

@lru_cache(maxsize=1)
def load_threshold():
    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"File threshold tidak ditemukan: {THRESHOLD_PATH}"
        )

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    threshold = float(config["threshold"])

    if not 0 < threshold < 1:
        raise ValueError(f"Threshold tidak valid: {threshold}")

    return threshold


# ============================================================
# ARSITEKTUR DAN LOAD MODEL
# ============================================================

@lru_cache(maxsize=1)
def load_model():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {CHECKPOINT_PATH}"
        )

    model = models.resnet50(weights=None)

    num_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(256, 1)
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Format checkpoint tidak sesuai.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint tidak memiliki model_state_dict."
        )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# VISUALISASI
# ============================================================

def create_visualization(original_rgb, resized_rgb):

    original = Image.fromarray(original_rgb).convert("RGB")
    resized = Image.fromarray(resized_rgb).convert("RGB")

    panel_width = 900
    image_height = 420
    header_height = 55

    panel = Image.new(
        "RGB",
        (panel_width, image_height + header_height),
        (245, 247, 250)
    )

    draw = ImageDraw.Draw(panel)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
        small_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    draw.text(
        (25, 15),
        "INPUT IMAGE",
        fill=(25, 45, 65),
        font=font
    )

    draw.text(
        (480, 15),
        "RESNET50 INPUT (224 x 224)",
        fill=(25, 45, 65),
        font=font
    )

    original.thumbnail((420, image_height - 30))
    resized = resized.resize((350, 350))

    x1 = (440 - original.width) // 2
    y1 = header_height + (image_height - original.height) // 2

    panel.paste(original, (x1, y1))
    panel.paste(resized, (500, header_height + 35))

    draw.text(
        (25, panel.height - 25),
        f"Original: {original_rgb.shape[1]} x {original_rgb.shape[0]} pixels",
        fill=(70, 80, 90),
        font=small_font
    )

    return np.array(panel)


# ============================================================
# INFERENCE
# ============================================================

def run_method3(image_rgb):

    if image_rgb is None:
        raise ValueError("Citra input kosong.")

    image_rgb = np.asarray(image_rgb)

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Input harus berupa citra RGB tiga kanal.")

    image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    original_image = Image.fromarray(image_rgb).convert("RGB")

    resized_image = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    input_tensor = eval_transform(original_image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    model = load_model()
    threshold = load_threshold()

    with torch.inference_mode():
        output = model(input_tensor)
        probability_high = torch.sigmoid(output).item()

    probability_normal = 1.0 - probability_high

    prediction = (
        1 if probability_high >= threshold else 0
    )

    probabilities = {
        "Normal": probability_normal,
        "High Pressure": probability_high,
    }

    visualization = create_visualization(
        image_rgb,
        np.array(resized_image)
    )

    return {
        "prediction": prediction,
        "class_name": CLASS_NAMES[prediction],
        "probabilities": probabilities,
        "threshold": threshold,
        "visualization": visualization,
        "input_size": IMAGE_SIZE,
        "device": str(DEVICE),
    }
