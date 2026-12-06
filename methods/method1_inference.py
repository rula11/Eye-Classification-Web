from pathlib import Path
from functools import lru_cache

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.morphology import reconstruction


# ============================================================
# KONFIGURASI
# ============================================================

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models" / "method1"
)

MODEL_PATH = MODEL_DIR / "SVM_probability.joblib"

IMAGE_SIZE = (600, 400)
FEATURES = ["ratio", "mrl", "rap"]

CLASS_NAMES = {
    0: "Normal",
    1: "High Pressure"
}


# ============================================================
# LOAD ENAM MODEL
# ============================================================

MODEL_PATHS = {
    "Decision Tree": MODEL_DIR / "Decision_Tree.joblib",
    "Random Forest": MODEL_DIR / "Random_Forest.joblib",
    "SVM": MODEL_DIR / "SVM_probability.joblib",
    "KNN": MODEL_DIR / "KNN.joblib",
    "Gradient Boosting": MODEL_DIR / "Gradient_Boosting.joblib",
    "XGBoost": MODEL_DIR / "XGBoost.joblib",
}


@lru_cache(maxsize=1)
def load_models():
    models = {}

    for name, model_path in MODEL_PATHS.items():
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model {name} tidak ditemukan: {model_path}"
            )

        models[name] = joblib.load(model_path)

    return models


# ============================================================
# MRL
# ============================================================

def calculate_mrl(roi):

    if roi is None or roi.size == 0:
        raise ValueError("ROI kosong saat menghitung MRL.")

    R_mean = np.mean(roi[:, :, 0])
    G_mean = np.mean(roi[:, :, 1])
    B_mean = np.mean(roi[:, :, 2])

    return float(
        ((3 * R_mean) - G_mean - B_mean) / (3 * 255)
    )


# ============================================================
# SEGMENTASI VESSEL
# ============================================================

def vessel_segmentation(roi):

    if roi is None or roi.size == 0:
        raise ValueError("ROI kosong saat segmentasi vessel.")

    green = roi[:, :, 1]

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    green_clahe = clahe.apply(green)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (15, 15)
    )

    blackhat = cv2.morphologyEx(
        green_clahe,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    _, vessel = cv2.threshold(
        blackhat,
        40,
        255,
        cv2.THRESH_BINARY
    )

    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(vessel)
    )

    clean = np.zeros_like(vessel)

    for i in range(1, num_labels):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > 20:
            clean[labels == i] = 255

    return clean, green_clahe, blackhat


# ============================================================
# EKSTRAKSI FITUR
# ============================================================

def extract_features(image_rgb):

    if image_rgb is None:
        raise ValueError("Citra tidak valid.")

    image_rgb = np.asarray(image_rgb)

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Citra harus memiliki tiga kanal RGB.")

    image_rgb = np.clip(
        image_rgb, 0, 255
    ).astype(np.uint8)

    image_rgb = np.ascontiguousarray(image_rgb)

    # --------------------------------------------------------
    # RESIZE
    # --------------------------------------------------------

    img_resize = cv2.resize(
        image_rgb,
        IMAGE_SIZE
    )

    # --------------------------------------------------------
    # RED CHANNEL
    # --------------------------------------------------------

    red = img_resize[:, :, 0]

    # --------------------------------------------------------
    # MORPHOLOGICAL RECONSTRUCTION
    # --------------------------------------------------------

    seed = red.copy()
    seed[1:-1, 1:-1] = red.min()

    reconstructed = reconstruction(
        seed,
        red,
        method="dilation"
    )

    reconstructed = np.clip(
        reconstructed,
        0,
        255
    ).astype(np.uint8)

    # --------------------------------------------------------
    # ADAPTIVE THRESHOLD
    # --------------------------------------------------------

    adaptive = cv2.adaptiveThreshold(
        reconstructed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5
    )

    # --------------------------------------------------------
    # PUPIL MASK
    # --------------------------------------------------------

    _, pupil_mask = cv2.threshold(
        reconstructed,
        40,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((5, 5), np.uint8)

    pupil_mask = cv2.morphologyEx(
        pupil_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    pupil_mask = cv2.morphologyEx(
        pupil_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # --------------------------------------------------------
    # PUPIL DETECTION
    # --------------------------------------------------------

    pupil_contours, _ = cv2.findContours(
        pupil_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(pupil_contours) == 0:
        raise ValueError("Pupil tidak terdeteksi.")

    pupil_contour = max(
        pupil_contours,
        key=cv2.contourArea
    )

    (px, py), pupil_radius = (
        cv2.minEnclosingCircle(pupil_contour)
    )

    px = int(px)
    py = int(py)
    pupil_radius = int(pupil_radius)

    if pupil_radius <= 0:
        raise ValueError("Radius pupil tidak valid.")

    # --------------------------------------------------------
    # IRIS DETECTION
    # --------------------------------------------------------

    iris_img = cv2.GaussianBlur(
        adaptive,
        (9, 9),
        2
    )

    circles = cv2.HoughCircles(
        iris_img,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=200,
        param1=50,
        param2=25,
        minRadius=130,
        maxRadius=180
    )

    if circles is None:
        raise ValueError("Iris tidak terdeteksi.")

    circles = np.round(
        circles[0, :]
    ).astype(int)

    ix, iy, iris_radius = circles[0]

    if iris_radius <= 0:
        raise ValueError("Radius iris tidak valid.")

    # --------------------------------------------------------
    # RATIO PUPIL / IRIS
    # --------------------------------------------------------

    ratio = pupil_radius / iris_radius

    # --------------------------------------------------------
    # ROI SCLERA
    # --------------------------------------------------------

    height, width = img_resize.shape[:2]

    y1 = int(iy + iris_radius / 3)
    y2 = int(iy + iris_radius / 2)

    left_x1 = int(ix - 2 * iris_radius)
    left_x2 = int(ix - iris_radius)

    right_x1 = int(ix + iris_radius)
    right_x2 = int(ix + 2 * iris_radius)

    y1 = int(np.clip(y1, 0, height))
    y2 = int(np.clip(y2, 0, height))

    left_x1 = int(np.clip(left_x1, 0, width))
    left_x2 = int(np.clip(left_x2, 0, width))

    right_x1 = int(np.clip(right_x1, 0, width))
    right_x2 = int(np.clip(right_x2, 0, width))

    if y2 <= y1:
        raise ValueError("ROI vertikal tidak valid.")

    if left_x2 <= left_x1:
        raise ValueError("ROI kiri tidak valid.")

    if right_x2 <= right_x1:
        raise ValueError("ROI kanan tidak valid.")

    # --------------------------------------------------------
    # CROP ROI
    # --------------------------------------------------------

    left_roi = img_resize[
        y1:y2,
        left_x1:left_x2
    ]

    right_roi = img_resize[
        y1:y2,
        right_x1:right_x2
    ]

    if left_roi.size == 0 or right_roi.size == 0:
        raise ValueError("ROI kiri atau kanan kosong.")

    # --------------------------------------------------------
    # MRL
    # --------------------------------------------------------

    left_mrl = calculate_mrl(left_roi)
    right_mrl = calculate_mrl(right_roi)

    mrl = (left_mrl + right_mrl) / 2

    # --------------------------------------------------------
    # VESSEL SEGMENTATION
    # --------------------------------------------------------

    left_vessel, left_green, left_blackhat = (
        vessel_segmentation(left_roi)
    )

    right_vessel, right_green, right_blackhat = (
        vessel_segmentation(right_roi)
    )

    # --------------------------------------------------------
    # RAP
    # --------------------------------------------------------

    left_rap = (
        np.sum(left_vessel > 0) / left_vessel.size
    )

    right_rap = (
        np.sum(right_vessel > 0) / right_vessel.size
    )

    rap = (left_rap + right_rap) / 2

    # --------------------------------------------------------
    # VISUALISASI PUPIL DAN IRIS
    # --------------------------------------------------------

    pupil_display = img_resize.copy()

    cv2.circle(
        pupil_display,
        (px, py),
        pupil_radius,
        (0, 255, 0),
        2
    )

    iris_pupil_display = img_resize.copy()

    cv2.circle(
        iris_pupil_display,
        (ix, iy),
        int(iris_radius),
        (255, 0, 0),
        2
    )

    cv2.circle(
        iris_pupil_display,
        (px, py),
        pupil_radius,
        (0, 255, 0),
        2
    )

    roi_display = img_resize.copy()

    cv2.circle(
        roi_display,
        (ix, iy),
        int(iris_radius),
        (255, 0, 0),
        2
    )

    cv2.rectangle(
        roi_display,
        (left_x1, y1),
        (left_x2, y2),
        (0, 255, 0),
        2
    )

    cv2.rectangle(
        roi_display,
        (right_x1, y1),
        (right_x2, y2),
        (0, 255, 0),
        2
    )

    # --------------------------------------------------------
    # HASIL FITUR DAN VISUALISASI
    # --------------------------------------------------------

    features = {
        "ratio": float(ratio),
        "mrl": float(mrl),
        "rap": float(rap)
    }

    visualization = {
        "resized": img_resize,
        "reconstructed": reconstructed,
        "adaptive": adaptive,
        "pupil_mask": pupil_mask,
        "pupil_detection": pupil_display,
        "iris_pupil_detection": iris_pupil_display,
        "roi_detection": roi_display,
        "left_roi": left_roi,
        "right_roi": right_roi,
        "left_green_clahe": left_green,
        "right_green_clahe": right_green,
        "left_blackhat": left_blackhat,
        "right_blackhat": right_blackhat,
        "left_vessel": left_vessel,
        "right_vessel": right_vessel,
        "left_mrl": float(left_mrl),
        "right_mrl": float(right_mrl),
        "left_rap": float(left_rap),
        "right_rap": float(right_rap),
        "pupil_circle": (px, py, pupil_radius),
        "iris_circle": (int(ix), int(iy), int(iris_radius))
    }

    return features, visualization


# ============================================================
# KLASIFIKASI ENAM MODEL
# ============================================================

def classify_features(features):

    models = load_models()

    X = pd.DataFrame(
        [[
            features["ratio"],
            features["mrl"],
            features["rap"]
        ]],
        columns=FEATURES,
        dtype=np.float64
    )

    predictions = {}

    for name, model in models.items():

        prediction = int(model.predict(X)[0])

        probabilities = None

        if hasattr(model, "predict_proba"):
            try:
                raw_probabilities = model.predict_proba(X)[0]
                probabilities = {
                    str(int(label)): float(probability)
                    for label, probability in zip(
                        model.classes_,
                        raw_probabilities
                    )
                }
            except Exception:
                probabilities = None

        predictions[name] = {
            "prediction": prediction,
            "class_name": CLASS_NAMES[prediction],
            "probabilities": probabilities
        }

    return predictions


# ============================================================
# FUNGSI UTAMA METODE 1
# ============================================================

def run_method1(image_rgb):

    features, visualization = extract_features(image_rgb)

    predictions = classify_features(features)

    return {
        "features": features,
        "predictions": predictions,
        "visualization": visualization
    }
