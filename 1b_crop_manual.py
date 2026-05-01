"""
Herramienta de recorte manual para granos de arroz.

Uso:
    py 1b_crop_manual.py
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


INPUT_DIR = Path("data/imagenes")
OUTPUT_DIR = Path("data/imagenes_crop")
CLASSES = ["sano", "quebrado", "tiza"]
OUTPUT_SIZE = 224
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def square_resize(image: np.ndarray, size: int = OUTPUT_SIZE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y_offset = (size - new_height) // 2
    x_offset = (size - new_width) // 2
    canvas[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized
    return canvas


class CropApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Recorte manual de granos de arroz")
        self.geometry("1000x700")
        self.configure(bg="#23303b")

        self.images: list[tuple[str, Path]] = []
        for class_name in CLASSES:
            class_dir = INPUT_DIR / class_name
            if not class_dir.exists():
                continue
            for file_path in sorted(class_dir.iterdir()):
                if file_path.suffix.lower() in VALID_EXTS:
                    self.images.append((class_name, file_path))

        if not self.images:
            messagebox.showerror("Error", f"No se encontraron imagenes en {INPUT_DIR}")
            self.destroy()
            return

        self.current_index = 0
        self.image_cv: np.ndarray | None = None
        self.tk_image = None
        self.scale = 1.0
        self.rect_id = None
        self.start_x = None
        self.start_y = None
        self.end_x = None
        self.end_y = None

        self._build_ui()
        self._load_image()

        self.bind("<Return>", lambda _event: self._save_crop())
        self.bind("<space>", lambda _event: self._next_image())
        self.bind("<Escape>", lambda _event: self.destroy())

    def _build_ui(self) -> None:
        top = tk.Frame(self, bg="#23303b", pady=10)
        top.pack(fill="x")

        self.info_label = tk.Label(
            top,
            text="",
            font=("Segoe UI", 12, "bold"),
            bg="#23303b",
            fg="white",
        )
        self.info_label.pack(side="left", padx=20)

        tk.Label(
            top,
            text="[Enter]=Guardar  [Espacio]=Saltar",
            font=("Segoe UI", 10),
            bg="#23303b",
            fg="#d3d7dc",
        ).pack(side="left", padx=20)

        tk.Button(
            top,
            text="Guardar",
            command=self._save_crop,
            bg="#16a085",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
        ).pack(side="right", padx=10)

        tk.Button(
            top,
            text="Saltar",
            command=self._next_image,
            bg="#6c7a89",
            fg="white",
            font=("Segoe UI", 10),
            relief="flat",
        ).pack(side="right", padx=10)

        frame = tk.Frame(self, bg="#000000")
        frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(frame, bg="#000000", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(anchor="center", expand=True)

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _load_image(self) -> None:
        if self.current_index >= len(self.images):
            messagebox.showinfo("Listo", "Ya revisaste todas las imagenes. Ahora puedes entrenar.")
            self.destroy()
            return

        class_name, file_path = self.images[self.current_index]
        self.info_label.config(
            text=f"Clase: {class_name.upper()} | Imagen {self.current_index + 1} de {len(self.images)}"
        )

        self.image_cv = cv2.imread(str(file_path))
        if self.image_cv is None:
            self._next_image()
            return

        height, width = self.image_cv.shape[:2]
        max_width, max_height = 900, 600
        self.scale = min(max_width / width, max_height / height)

        display_width = int(width * self.scale)
        display_height = int(height * self.scale)

        rgb = cv2.cvtColor(self.image_cv, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb).resize((display_width, display_height), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(pil_image)

        self.canvas.config(width=display_width, height=display_height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_image)

        self.rect_id = None
        self.start_x = self.start_y = self.end_x = self.end_y = None

    def _on_press(self, event) -> None:
        self.start_x = event.x
        self.start_y = event.y
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x,
            self.start_y,
            self.start_x,
            self.start_y,
            outline="#00ff88",
            width=2,
        )

    def _on_drag(self, event) -> None:
        self.end_x, self.end_y = event.x, event.y
        self.canvas.coords(self.rect_id, self.start_x, self.start_y, self.end_x, self.end_y)

    def _on_release(self, event) -> None:
        self.end_x, self.end_y = event.x, event.y

    def _save_crop(self) -> None:
        if self.image_cv is None:
            return
        if self.rect_id is None or self.start_x is None or self.end_x is None:
            messagebox.showwarning("Aviso", "Dibuja primero un rectangulo sobre el grano.")
            return

        class_name, file_path = self.images[self.current_index]
        x1, x2 = sorted((self.start_x, self.end_x))
        y1, y2 = sorted((self.start_y, self.end_y))

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return

        ox1, ox2 = int(x1 / self.scale), int(x2 / self.scale)
        oy1, oy2 = int(y1 / self.scale), int(y2 / self.scale)

        width = ox2 - ox1
        height = oy2 - oy1
        pad_x = int(width * 0.10)
        pad_y = int(height * 0.10)

        img_height, img_width = self.image_cv.shape[:2]
        fx1 = max(0, ox1 - pad_x)
        fx2 = min(img_width, ox2 + pad_x)
        fy1 = max(0, oy1 - pad_y)
        fy2 = min(img_height, oy2 + pad_y)

        crop = self.image_cv[fy1:fy2, fx1:fx2]
        output_dir = OUTPUT_DIR / class_name
        output_dir.mkdir(parents=True, exist_ok=True)
        final_image = square_resize(crop)
        cv2.imwrite(str(output_dir / file_path.name), final_image)

        self.canvas.create_rectangle(x1, y1, x2, y2, outline="white", width=4, fill="white", stipple="gray25")
        self.after(50, self._next_image)

    def _next_image(self) -> None:
        self.current_index += 1
        self._load_image()


if __name__ == "__main__":
    app = CropApp()
    app.mainloop()
