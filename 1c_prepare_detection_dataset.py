"""
Prepara un dataset de deteccion YOLO a partir de fotos completas.

Uso:
    python 1c_prepare_detection_dataset.py
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml


SOURCE_DIR = Path("data/imagenes")
DATASET_DIR = Path("data/dataset_detect")
CLASSES = ["sano", "quebrado", "tiza"]
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_RATIO = 0.80
RANDOM_SEED = 42


@dataclass
class Annotation:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def detect_main_grain(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    bright_mask = cv2.inRange(gray, 95, 255)
    low_saturation_mask = cv2.inRange(s_channel, 0, 120)
    value_mask = cv2.inRange(v_channel, 90, 255)
    mask = cv2.bitwise_and(bright_mask, low_saturation_mask)
    mask = cv2.bitwise_and(mask, value_mask)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    height, width = gray.shape
    best_contour = None
    best_score = -1.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 60:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w <= 3 or h <= 3:
            continue

        box_area = w * h
        aspect_ratio = max(w, h) / max(min(w, h), 1)
        if aspect_ratio < 1.1 or aspect_ratio > 12.0:
            continue
        if box_area > (height * width) * 0.25:
            continue

        extent = area / max(box_area, 1)
        hull = cv2.convexHull(contour)
        hull_area = max(cv2.contourArea(hull), 1.0)
        solidity = area / hull_area

        score = area + (solidity * 80.0) + (extent * 50.0)
        if score > best_score:
            best_score = score
            best_contour = contour

    if best_contour is None:
        return None

    x, y, w, h = cv2.boundingRect(best_contour)
    pad_x = max(6, int(w * 0.18))
    pad_y = max(6, int(h * 0.18))
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)
    return x1, y1, x2, y2


def to_yolo_annotation(box, image_width: int, image_height: int, class_id: int) -> Annotation:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    x_center = x1 + width / 2
    y_center = y1 + height / 2
    return Annotation(
        class_id=class_id,
        x_center=x_center / image_width,
        y_center=y_center / image_height,
        width=width / image_width,
        height=height / image_height,
    )


def write_label_file(label_path: Path, annotation: Annotation) -> None:
    label_path.write_text(
        (
            f"{annotation.class_id} "
            f"{annotation.x_center:.6f} "
            f"{annotation.y_center:.6f} "
            f"{annotation.width:.6f} "
            f"{annotation.height:.6f}\n"
        ),
        encoding="utf-8",
    )


def prepare_dirs() -> None:
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def create_dataset_yaml() -> None:
    config = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    with (DATASET_DIR / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)


def main() -> None:
    print("=" * 60)
    print("  PREPARACION DEL DATASET DE DETECCION")
    print("=" * 60)

    prepare_dirs()
    random.seed(RANDOM_SEED)

    summary = {name: {"train": 0, "val": 0, "skipped": 0} for name in CLASSES}

    for class_name in CLASSES:
        class_dir = SOURCE_DIR / class_name
        files = [path for path in sorted(class_dir.iterdir()) if path.suffix.lower() in VALID_EXTS]
        random.shuffle(files)

        split_index = max(1, int(len(files) * TRAIN_RATIO))
        split_map = {
            "train": files[:split_index],
            "val": files[split_index:],
        }

        if not split_map["val"] and split_map["train"]:
            split_map["val"] = [split_map["train"].pop()]

        for split_name, split_files in split_map.items():
            for file_path in split_files:
                image = cv2.imread(str(file_path))
                if image is None:
                    summary[class_name]["skipped"] += 1
                    continue

                box = detect_main_grain(image)
                if box is None:
                    summary[class_name]["skipped"] += 1
                    continue

                image_height, image_width = image.shape[:2]
                annotation = to_yolo_annotation(box, image_width, image_height, CLASS_TO_ID[class_name])

                image_target = DATASET_DIR / "images" / split_name / file_path.name
                label_target = DATASET_DIR / "labels" / split_name / f"{file_path.stem}.txt"

                shutil.copy2(file_path, image_target)
                write_label_file(label_target, annotation)
                summary[class_name][split_name] += 1

    create_dataset_yaml()

    print("\nResumen:")
    for class_name, stats in summary.items():
        print(
            f"  - {class_name:9} "
            f"train={stats['train']:3} "
            f"val={stats['val']:3} "
            f"omitidas={stats['skipped']:3}"
        )

    print(f"\nDataset listo en: {DATASET_DIR.resolve()}")


if __name__ == "__main__":
    main()
