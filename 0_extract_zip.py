"""
Paso 0: extraer Arroz.zip a la estructura esperada por el proyecto.

Uso:
    py 0_extract_zip.py
"""

from __future__ import annotations

import shutil
import unicodedata
import zipfile
from pathlib import Path


ZIP_PATH = Path("Arroz.zip")
DEST_DIR = Path("data/imagenes")

CLASS_MAP = {
    "arroz sano": "sano",
    "arroz quebrado": "quebrado",
    "arroz tiza": "tiza",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def slug_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_text.lower().strip().split())


def clean_destination() -> None:
    if DEST_DIR.exists():
        shutil.rmtree(DEST_DIR)
    DEST_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=" * 60)
    print("  EXTRACCION DEL DATASET DE ARROZ")
    print("=" * 60)

    if not ZIP_PATH.exists():
        print(f"No se encontro el archivo: {ZIP_PATH}")
        return

    clean_destination()
    counts: dict[str, int] = {name: 0 for name in CLASS_MAP.values()}

    with zipfile.ZipFile(ZIP_PATH) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue

            inner_path = Path(member.filename)
            if len(inner_path.parts) < 2:
                continue

            raw_class = slug_text(inner_path.parts[0])
            class_name = CLASS_MAP.get(raw_class)
            if not class_name:
                continue

            if inner_path.suffix.lower() not in VALID_EXTS:
                continue

            target_dir = DEST_DIR / class_name
            target_dir.mkdir(parents=True, exist_ok=True)

            target_file = target_dir / inner_path.name
            with zf.open(member) as src, target_file.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[class_name] += 1

    print("\nImagenes extraidas:")
    for class_name, count in counts.items():
        print(f"  - {class_name:9}: {count}")

    print(f"\nSalida: {DEST_DIR.resolve()}")


if __name__ == "__main__":
    main()
