"""
Logica compartida para analizar imagenes de arroz.
"""

from __future__ import annotations

import os
import platform as _plat
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
YOLO_CONFIG_DIR = ROOT_DIR / "yolo_cfg"
YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

from ultralytics import YOLO


_orig_machine = _plat.machine


def _safe_machine():
    try:
        return _orig_machine()
    except Exception:
        return "AMD64"


_plat.machine = _safe_machine

MODEL_PATH = ROOT_DIR / "modelo_arroz.pt"
DEFAULT_CONFIDENCE = 0.95
MIN_AREA_GRAIN = 1500
MAX_AREA_FRACTION = 0.60

COLORS_BGR = {
    "sano": (50, 205, 50),
    "quebrado": (0, 140, 255),
    "tiza": (200, 200, 200),
}

LABELS = {
    "sano": "SANO",
    "quebrado": "QUEBRADO",
    "tiza": "TIZA",
}

_MODEL = None


def get_model() -> YOLO:
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No se encontro el modelo: {MODEL_PATH}")
        _MODEL = YOLO(str(MODEL_PATH))
    return _MODEL


def detect_grains(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = frame.shape[:2]
    total_area = height * width
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    border = 10
    thresh[:border, :] = 0
    thresh[-border:, :] = 0
    thresh[:, :border] = 0
    thresh[:, -border:] = 0

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grains = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > width * 0.85 or h > height * 0.85:
            continue
        area = w * h
        if area < MIN_AREA_GRAIN:
            continue
        if area > total_area * MAX_AREA_FRACTION:
            continue
        grains.append((x, y, w, h))
    return grains


def classify_crop(model: YOLO, frame: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[str | None, float]:
    margin = 10
    height, width = frame.shape[:2]
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(width, x + w + margin)
    y2 = min(height, y + h + margin)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, 0.0

    results = model(crop, verbose=False)
    probs = results[0].probs
    class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    class_name = model.names[class_id]
    return class_name, confidence


def analyze_frame(model: YOLO, frame: np.ndarray, conf_min: float):
    grains = detect_grains(frame)
    counts = {"sano": 0, "quebrado": 0, "tiza": 0}
    valid_confidences: list[float] = []

    for x, y, w, h in grains:
        class_name, confidence = classify_crop(model, frame, x, y, w, h)
        if class_name is None or confidence < conf_min:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 2)
            continue

        color = COLORS_BGR.get(class_name, (200, 200, 200))
        label = f"{LABELS.get(class_name, class_name)} {confidence:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y - 5, th + 5)
        cv2.rectangle(frame, (x, ty - th - 4), (x + tw + 4, ty + 2), color, -1)
        cv2.putText(frame, label, (x + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if class_name in counts:
            counts[class_name] += 1
            valid_confidences.append(confidence)

    return frame, counts, valid_confidences


def analyze_image_file(input_path: Path, output_path: Path, confidence: float = DEFAULT_CONFIDENCE) -> dict:
    model = get_model()
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise RuntimeError("No se pudo leer la imagen de entrada.")

    height, width = frame.shape[:2]
    if width > 1920 or height > 1080:
        scale = min(1920 / width, 1080 / height)
        frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

    processed, counts, confidences = analyze_frame(model, frame, confidence)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), processed)

    average_confidence = float(sum(confidences) / len(confidences)) if confidences else 0.0
    total_detected = int(sum(counts.values()))
    return {
        "counts": counts,
        "average_confidence": average_confidence,
        "total_detected": total_detected,
        "output_image": str(output_path.resolve()),
    }
