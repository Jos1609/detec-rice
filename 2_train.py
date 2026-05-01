"""
Entrenamiento del clasificador de granos de arroz.

Uso:
    python 2_train.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split
from ultralytics import YOLO


SOURCE_DIR = Path("data/imagenes_crop")
DATASET_DIR = Path("data/dataset")
CLASES = ["sano", "quebrado", "tiza"]
VAL_SIZE = 0.20
EPOCHS = 80
IMG_SIZE = 224
BATCH = 16
MODELO_BASE = "yolov8n-cls.pt"
RUN_NAME = "arroz_detector"


def preparar_dataset():
    print("\nPreparando dataset (train/val split)...")

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    totales = {}

    for clase in CLASES:
        carpeta = SOURCE_DIR / clase
        if not carpeta.exists():
            print(f"  [!] No encontrada: {carpeta}")
            continue

        imagenes = [
            f
            for f in carpeta.glob("*")
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]

        if not imagenes:
            print(f"  [!] Sin imagenes en: {carpeta}")
            continue

        train_imgs, val_imgs = train_test_split(imagenes, test_size=VAL_SIZE, random_state=42)

        for split, imgs in [("train", train_imgs), ("val", val_imgs)]:
            dest = DATASET_DIR / split / clase
            dest.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                shutil.copy2(img, dest / img.name)

        totales[clase] = {"train": len(train_imgs), "val": len(val_imgs)}
        print(f"  [OK] {clase:10} -> train: {len(train_imgs):3} | val: {len(val_imgs):3}")

    print(f"\nDataset guardado en: {DATASET_DIR}/")
    return totales


def entrenar():
    print("\n" + "=" * 55)
    print("  Iniciando entrenamiento YOLOv8n-cls")
    print("=" * 55)
    print(f"  Epocas   : {EPOCHS}")
    print(f"  Img size : {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Batch    : {BATCH}")
    print("  Device   : CPU")
    print("=" * 55)

    model = YOLO(MODELO_BASE)

    results = model.train(
        data=str(DATASET_DIR),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device="cpu",
        name=RUN_NAME,
        exist_ok=True,
        patience=20,
        optimizer="Adam",
        lr0=0.001,
        dropout=0.3,
        verbose=True,
        plots=True,
    )

    posibles = list(Path(".").rglob(f"{RUN_NAME}/weights/best.pt"))
    if posibles:
        mejor_modelo = posibles[0]
        shutil.copy2(mejor_modelo, "modelo_arroz.pt")
        print(f"\n[OK] Modelo guardado como: modelo_arroz.pt (fuente: {mejor_modelo})")
    else:
        print("\n[!] No se encontro best.pt. Busca manualmente en la carpeta runs/")

    return results


def main():
    print("=" * 55)
    print("  ENTRENAMIENTO - Detector de Granos de Arroz")
    print("=" * 55)

    if not SOURCE_DIR.exists():
        print(f"\nNo existe la carpeta {SOURCE_DIR}")
        print("Ejecuta primero el recorte manual.")
        return

    total = sum(len(list((SOURCE_DIR / c).glob("*"))) for c in CLASES if (SOURCE_DIR / c).exists())
    print(f"\nImagenes disponibles: {total}")

    if total == 0:
        print("No hay imagenes. Ejecuta primero el recorte manual.")
        return

    preparar_dataset()
    entrenar()

    print("\n" + "=" * 55)
    print("  Entrenamiento completado")
    print("  Ahora ejecuta: python app.py")
    print("=" * 55)


if __name__ == "__main__":
    main()
