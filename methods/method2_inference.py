from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib


# ============================================================
# PATH DAN KONFIGURASI
# ============================================================

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = APP_DIR / "models" / "method2"

UNET_PATH = MODEL_DIR / "best_unet.pth"
CLASSIFIER_DIR = MODEL_DIR

IMG_SIZE = 512
NUM_CLASSES = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_FILES = {
    "Decision Tree": "Decision_Tree.joblib",
    "Random Forest": "Random_Forest.joblib",
    "KNN": "KNN.joblib",
    "SVM": "SVM_probability.joblib",
    "Gradient Boosting": "Gradient_Boosting.joblib",
    "XGBoost": "XGBoost.joblib",
}

FEATURES = ["ratio", "MRL", "RAP"]


# ============================================================
# ARSITEKTUR U-NET (SAMA DENGAN METODE-2.PY)
# ============================================================

class DoubleConv(nn.Module):

    def __init__(self, inc, outc):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(inc, outc, 3, padding=1),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),

            nn.Conv2d(outc, outc, 3, padding=1),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):

    def __init__(self, n_classes=4):
        super().__init__()

        self.d1 = DoubleConv(3, 64)
        self.d2 = DoubleConv(64, 128)
        self.d3 = DoubleConv(128, 256)
        self.d4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(2)

        self.bridge = DoubleConv(512, 1024)

        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.c4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.c3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.c2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.c1 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):

        d1 = self.d1(x)
        d2 = self.d2(self.pool(d1))
        d3 = self.d3(self.pool(d2))
        d4 = self.d4(self.pool(d3))

        b = self.bridge(self.pool(d4))

        x = self.up4(b)
        x = torch.cat([x, d4], dim=1)
        x = self.c4(x)

        x = self.up3(x)
        x = torch.cat([x, d3], dim=1)
        x = self.c3(x)

        x = self.up2(x)
        x = torch.cat([x, d2], dim=1)
        x = self.c2(x)

        x = self.up1(x)
        x = torch.cat([x, d1], dim=1)
        x = self.c1(x)

        return self.out(x)


# ============================================================
# LOAD MODEL
# ============================================================

@lru_cache(maxsize=1)
def load_unet():

    if not UNET_PATH.exists():
        raise FileNotFoundError(
            f"Model U-Net tidak ditemukan: {UNET_PATH}"
        )

    model = UNet(NUM_CLASSES).to(DEVICE)

    state_dict = torch.load(
        UNET_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


@lru_cache(maxsize=1)
def load_classifiers():

    models = {}

    for name, filename in MODEL_FILES.items():

        path = CLASSIFIER_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Model {name} tidak ditemukan: {path}"
            )

        models[name] = joblib.load(path)

    return models


# ============================================================
# PREDIKSI MASK
# ============================================================

def predict_mask(image_rgb):

    original_h, original_w = image_rgb.shape[:2]

    resized = cv2.resize(
        image_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    tensor = resized.astype(
        np.float32
    ) / 255.0

    tensor = np.transpose(
        tensor,
        (2, 0, 1)
    )

    tensor = torch.tensor(
        tensor,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    model = load_unet()

    with torch.no_grad():

        output = model(tensor)

        prediction = torch.argmax(
            output,
            dim=1
        ).squeeze(0).cpu().numpy()

    prediction = cv2.resize(
        prediction.astype(np.uint8),
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )

    return prediction


# ============================================================
# DETEKSI LINGKARAN
# ============================================================

def get_largest_circle(mask):

    binary = mask.astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    largest = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest) <= 0:
        return None

    (cx, cy), radius = cv2.minEnclosingCircle(largest)

    return (
        int(round(cx)),
        int(round(cy)),
        float(radius)
    )


# ============================================================
# ROI SCLERA
# ============================================================

def get_sclera_rois(image_shape, iris_circle):

    h, w = image_shape[:2]

    cx, cy, radius = iris_circle

    y1 = int(cy + radius / 3)
    y2 = int(cy + radius / 2)

    left_x1 = int(cx - 2 * radius)
    left_x2 = int(cx - radius)

    right_x1 = int(cx + radius)
    right_x2 = int(cx + 2 * radius)

    def clip_box(x1, y1, x2, y2):

        x1 = max(0, min(w, x1))
        x2 = max(0, min(w, x2))

        y1 = max(0, min(h, y1))
        y2 = max(0, min(h, y2))

        return x1, y1, x2, y2

    left_box = clip_box(
        left_x1, y1, left_x2, y2
    )

    right_box = clip_box(
        right_x1, y1, right_x2, y2
    )

    return left_box, right_box


# ============================================================
# EKSTRAKSI MRL
# ============================================================

def extract_mrl(rgb_image, roi_mask):

    pixels = rgb_image[roi_mask]

    if len(pixels) == 0:
        return np.nan

    R_mean = np.mean(pixels[:, 0])
    G_mean = np.mean(pixels[:, 1])
    B_mean = np.mean(pixels[:, 2])

    mrl = (
        (3 * R_mean) - G_mean - B_mean
    ) / (3 * 255.0)

    return float(mrl)


# ============================================================
# EKSTRAKSI RAP
# ============================================================

def extract_vessels(rgb_image, roi_mask):

    green = rgb_image[:, :, 1]

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    green_clahe = clahe.apply(green)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 15)
    )

    blackhat = cv2.morphologyEx(
        green_clahe,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    _, binary = cv2.threshold(
        blackhat,
        20,
        255,
        cv2.THRESH_BINARY
    )

    binary = cv2.bitwise_and(
        binary,
        binary,
        mask=roi_mask.astype(np.uint8) * 255
    )

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    cleaned = np.zeros_like(binary)

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > 20:
            cleaned[labels == i] = 255

    return cleaned


# ============================================================
# EKSTRAKSI FITUR SATU CITRA
# ============================================================

def extract_features(image_rgb):

    if image_rgb is None:
        raise ValueError("Citra tidak valid.")

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Citra harus memiliki tiga kanal RGB.")

    image_rgb = np.ascontiguousarray(
        image_rgb.astype(np.uint8)
    )

    mask = predict_mask(image_rgb)

    sclera_mask = mask == 1
    iris_mask = mask == 2
    pupil_mask = mask == 3

    iris_circle = get_largest_circle(iris_mask)
    pupil_circle = get_largest_circle(pupil_mask)

    if iris_circle is None:
        raise ValueError(
            "Segmentasi iris tidak berhasil mendeteksi lingkaran."
        )

    if pupil_circle is None:
        raise ValueError(
            "Segmentasi pupil tidak berhasil mendeteksi lingkaran."
        )

    _, _, iris_radius = iris_circle
    _, _, pupil_radius = pupil_circle

    if iris_radius <= 0:
        raise ValueError("Radius iris tidak valid.")

    ratio = pupil_radius / iris_radius

    left_box, right_box = get_sclera_rois(
        image_rgb.shape,
        iris_circle
    )

    h, w = image_rgb.shape[:2]

    roi_left = np.zeros((h, w), dtype=bool)
    roi_right = np.zeros((h, w), dtype=bool)

    lx1, ly1, lx2, ly2 = left_box
    rx1, ry1, rx2, ry2 = right_box

    if lx2 > lx1 and ly2 > ly1:
        roi_left[ly1:ly2, lx1:lx2] = True

    if rx2 > rx1 and ry2 > ry1:
        roi_right[ry1:ry2, rx1:rx2] = True

    roi_left = roi_left & sclera_mask
    roi_right = roi_right & sclera_mask

    roi_combined = roi_left | roi_right

    mrl_left = extract_mrl(
        image_rgb,
        roi_left
    )

    mrl_right = extract_mrl(
        image_rgb,
        roi_right
    )

    valid_mrl = [
        x for x in [mrl_left, mrl_right]
        if np.isfinite(x)
    ]

    mrl = (
        float(np.mean(valid_mrl))
        if len(valid_mrl) > 0
        else np.nan
    )

    left_vessel = extract_vessels(
        image_rgb,
        roi_left
    )

    right_vessel = extract_vessels(
        image_rgb,
        roi_right
    )

    roi_pixel_count = np.count_nonzero(
        roi_combined
    )

    if roi_pixel_count > 0:

        vessel_count = np.count_nonzero(
            (left_vessel > 0) | (right_vessel > 0)
        )

        rap = vessel_count / roi_pixel_count

    else:
        rap = np.nan

    features = {
        "ratio": float(ratio),
        "MRL": float(mrl),
        "RAP": float(rap),
    }

    visualization = {
        "mask": mask,
        "sclera_mask": sclera_mask,
        "iris_mask": iris_mask,
        "pupil_mask": pupil_mask,
        "iris_circle": iris_circle,
        "pupil_circle": pupil_circle,
        "left_box": left_box,
        "right_box": right_box,
        "left_vessel": left_vessel,
        "right_vessel": right_vessel,
    }

    return features, visualization


# ============================================================
# KLASIFIKASI ENAM MODEL
# ============================================================

def classify_features(features):

    models = load_classifiers()

    X = pd.DataFrame(
        [[
            features["ratio"],
            features["MRL"],
            features["RAP"]
        ]],
        columns=FEATURES,
        dtype=np.float64
    )

    results = {}

    for name, model in models.items():

        prediction = int(model.predict(X)[0])

        class_name = (
            "High Pressure"
            if prediction == 1
            else "Normal"
        )

        results[name] = {
            "prediction": prediction,
            "class_name": class_name,
        }

        # Probabilitas hanya ditampilkan jika model
        # memang menyediakan predict_proba.
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(X)[0]

            results[name]["probabilities"] = {
                str(label): float(probability)
                for label, probability
                in zip(model.classes_, probabilities)
            }

    return results


# ============================================================
# FUNGSI UTAMA INFERENSI
# ============================================================

def run_method2(image_rgb):

    features, visualization = extract_features(
        image_rgb
    )

    predictions = classify_features(
        features
    )

    return {
        "features": features,
        "visualization": visualization,
        "predictions": predictions,
    }
