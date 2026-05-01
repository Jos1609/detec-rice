"""
Detector de granos de arroz con GUI.

Uso:
    python app.py
"""

import platform as _plat

_orig_machine = _plat.machine


def _safe_machine():
    try:
        return _orig_machine()
    except Exception:
        return "AMD64"


_plat.machine = _safe_machine

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO

MODELO_PATH = "modelo_arroz.pt"
CONF_MINIMA = 0.50
MIN_AREA_GRANO = 1500
MAX_AREA_FRAC = 0.60

COLORES_BGR = {
    "sano": (50, 205, 50),
    "quebrado": (0, 140, 255),
    "tiza": (200, 200, 200),
}

COLORES_HEX = {
    "sano": "#27ae60",
    "quebrado": "#f39c12",
    "tiza": "#95a5a6",
}

ETIQUETAS = {
    "sano": "SANO",
    "quebrado": "QUEBRADO",
    "tiza": "TIZA",
}


def buscar_camaras(max_idx: int = 5) -> list[int]:
    disponibles = []
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                disponibles.append(i)
            cap.release()
    return disponibles


def detectar_granos(frame: np.ndarray):
    alto, ancho = frame.shape[:2]
    area_total = alto * ancho
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 10
    )

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    borde = 10
    thresh[:borde, :] = 0
    thresh[-borde:, :] = 0
    thresh[:, :borde] = 0
    thresh[:, -borde:] = 0

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    granos = []
    for cnt in contornos:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > ancho * 0.85 or h > alto * 0.85:
            continue
        area = w * h
        if area < MIN_AREA_GRANO:
            continue
        if area > area_total * MAX_AREA_FRAC:
            continue
        granos.append((x, y, w, h))
    return granos


def clasificar_recorte(model, frame, x, y, w, h):
    margen = 10
    alto, ancho = frame.shape[:2]
    x1 = max(0, x - margen)
    y1 = max(0, y - margen)
    x2 = min(ancho, x + w + margen)
    y2 = min(alto, y + h + margen)
    recorte = frame[y1:y2, x1:x2]
    if recorte.size == 0:
        return None, 0.0
    results = model(recorte, verbose=False)
    probs = results[0].probs
    clase_id = int(probs.top1)
    confianza = float(probs.top1conf)
    clase_str = model.names[clase_id]
    return clase_str, confianza


def analizar_frame(model, frame: np.ndarray, conf_min: float):
    granos = detectar_granos(frame)
    conteos = {"sano": 0, "quebrado": 0, "tiza": 0}

    for (x, y, w, h) in granos:
        clase, conf = clasificar_recorte(model, frame, x, y, w, h)
        if clase is None or conf < conf_min:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 2)
            continue

        color = COLORES_BGR.get(clase, (200, 200, 200))
        label = f"{ETIQUETAS.get(clase, clase)} {conf:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y - 5, th + 5)
        cv2.rectangle(frame, (x, ty - th - 4), (x + tw + 4, ty + 2), color, -1)
        cv2.putText(
            frame,
            label,
            (x + 2, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        if clase in conteos:
            conteos[clase] += 1

    return frame, conteos


class App(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Detector de Granos de Arroz")
        self.resizable(False, False)
        self.configure(bg="#1a1a2e")

        self.model = None
        self.cap = None
        self.corriendo = False
        self._thread = None
        self._ultimo_frame = None
        self.foto_num = 0
        self.conteos = {"sano": 0, "quebrado": 0, "tiza": 0}
        self.fps_val = 0.0

        self._build_ui()
        self._cargar_modelo()
        self._actualizar_camaras()
        self.protocol("WM_DELETE_WINDOW", self._al_cerrar)

    def _build_ui(self):
        font_title = ("Segoe UI", 16, "bold")
        font_small = ("Segoe UI", 9)

        header = tk.Frame(self, bg="#16213e", pady=10)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(
            header,
            text="DETECTOR DE GRANOS DE ARROZ",
            font=font_title,
            bg="#16213e",
            fg="#f0a500",
        ).pack()
        self.lbl_modelo_estado = tk.Label(
            header, text="Cargando modelo...", font=font_small, bg="#16213e", fg="#aaaaaa"
        )
        self.lbl_modelo_estado.pack()

        panel_izq = tk.Frame(self, bg="#1a1a2e", padx=15, pady=15, width=250)
        panel_izq.grid(row=1, column=0, sticky="nsew")
        panel_izq.grid_propagate(False)

        tk.Label(
            panel_izq, text="Camara", font=("Segoe UI", 10, "bold"), bg="#1a1a2e", fg="#ffffff"
        ).pack(anchor="w", pady=(0, 4))

        cam_frame = tk.Frame(panel_izq, bg="#1a1a2e")
        cam_frame.pack(fill="x")

        self.cam_var = tk.StringVar()
        self.combo_cam = ttk.Combobox(
            cam_frame, textvariable=self.cam_var, width=10, state="readonly", font=font_small
        )
        self.combo_cam.pack(side="left", expand=True, fill="x")

        self.btn_refresh = tk.Button(
            cam_frame,
            text="Actualizar",
            bg="#0f3460",
            fg="white",
            font=font_small,
            relief="flat",
            cursor="hand2",
            command=self._actualizar_camaras,
        )
        self.btn_refresh.pack(side="left", padx=(4, 0))

        tk.Label(
            panel_izq,
            text="Confianza minima",
            font=("Segoe UI", 10, "bold"),
            bg="#1a1a2e",
            fg="#ffffff",
        ).pack(anchor="w", pady=(16, 4))
        self.conf_var = tk.DoubleVar(value=CONF_MINIMA)
        self.lbl_conf = tk.Label(panel_izq, text="50%", font=font_small, bg="#1a1a2e", fg="#f0a500")
        self.lbl_conf.pack(anchor="e")
        slider = ttk.Scale(
            panel_izq,
            from_=0.2,
            to=0.95,
            variable=self.conf_var,
            orient="horizontal",
            command=self._on_conf_change,
        )
        slider.pack(fill="x")

        tk.Frame(panel_izq, bg="#1a1a2e", height=16).pack()
        self.btn_iniciar = tk.Button(
            panel_izq,
            text="INICIAR",
            bg="#27ae60",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
            pady=8,
            command=self._iniciar,
        )
        self.btn_iniciar.pack(fill="x")

        tk.Frame(panel_izq, bg="#1a1a2e", height=6).pack()
        self.btn_detener = tk.Button(
            panel_izq,
            text="DETENER",
            bg="#444444",
            fg="#888888",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            cursor="hand2",
            pady=8,
            state="disabled",
            command=self._detener,
        )
        self.btn_detener.pack(fill="x")

        tk.Frame(panel_izq, bg="#333355", height=1).pack(fill="x", pady=14)

        tk.Label(
            panel_izq,
            text="Estadisticas",
            font=("Segoe UI", 10, "bold"),
            bg="#1a1a2e",
            fg="#ffffff",
        ).pack(anchor="w", pady=(0, 8))

        self.lbl_total = tk.Label(
            panel_izq, text="0", font=("Segoe UI", 32, "bold"), bg="#1a1a2e", fg="#f0a500"
        )
        self.lbl_total.pack()
        tk.Label(panel_izq, text="granos detectados", font=font_small, bg="#1a1a2e", fg="#888888").pack()

        tk.Frame(panel_izq, bg="#1a1a2e", height=10).pack()

        self.contadores_ui = {}
        for clase, color_hex in COLORES_HEX.items():
            fila = tk.Frame(panel_izq, bg="#16213e", pady=6, padx=10)
            fila.pack(fill="x", pady=3)
            tk.Label(
                fila, text=ETIQUETAS[clase], font=("Segoe UI", 9, "bold"), bg="#16213e", fg=color_hex
            ).pack(side="left")
            lbl = tk.Label(fila, text="0", font=("Segoe UI", 18, "bold"), bg="#16213e", fg=color_hex)
            lbl.pack(side="right")
            self.contadores_ui[clase] = lbl

        tk.Frame(panel_izq, bg="#333355", height=1).pack(fill="x", pady=14)

        self.lbl_fps = tk.Label(panel_izq, text="FPS: --", font=font_small, bg="#1a1a2e", fg="#555577")
        self.lbl_fps.pack(anchor="w")

        self.btn_captura = tk.Button(
            panel_izq,
            text="Guardar captura",
            bg="#0f3460",
            fg="white",
            font=font_small,
            relief="flat",
            cursor="hand2",
            pady=6,
            command=self._guardar_captura,
        )
        self.btn_captura.pack(fill="x", pady=(6, 0))

        self.btn_cargar_img = tk.Button(
            panel_izq,
            text="Subir imagen",
            bg="#8e44ad",
            fg="white",
            font=font_small,
            relief="flat",
            cursor="hand2",
            pady=6,
            command=self._cargar_imagen,
        )
        self.btn_cargar_img.pack(fill="x", pady=(6, 0))

        self.lbl_video = tk.Label(self, bg="#000000", width=640, height=480)
        self.lbl_video.grid(row=1, column=1, padx=(0, 0), pady=0)
        self._mostrar_placeholder()

    def _cargar_modelo(self):
        if not Path(MODELO_PATH).exists():
            self.lbl_modelo_estado.config(
                text="modelo_arroz.pt no encontrado. Ejecuta 2_train.py", fg="#e74c3c"
            )
            return
        try:
            self.model = YOLO(MODELO_PATH)
            clases = list(self.model.names.values())
            self.lbl_modelo_estado.config(
                text=f"Modelo cargado | clases: {', '.join(clases)}", fg="#27ae60"
            )
        except Exception as e:
            self.lbl_modelo_estado.config(text=f"Error al cargar modelo: {e}", fg="#e74c3c")

    def _actualizar_camaras(self):
        self.lbl_modelo_estado.config(text="Buscando camaras...", fg="#f0a500")
        self.update()
        camaras = buscar_camaras()
        if camaras:
            opciones = [f"Camara {i}" for i in camaras]
            self.combo_cam["values"] = opciones
            self.combo_cam.current(0)
            self._indices_camaras = camaras
        else:
            self.combo_cam["values"] = ["Sin camaras"]
            self._indices_camaras = []

        if self.model:
            clases = list(self.model.names.values())
            self.lbl_modelo_estado.config(
                text=f"Modelo cargado | clases: {', '.join(clases)}", fg="#27ae60"
            )

    def _on_conf_change(self, val):
        v = float(val)
        self.lbl_conf.config(text=f"{v:.0%}")

    def _iniciar(self):
        if not self.model:
            messagebox.showerror("Error", "El modelo no esta cargado. Ejecuta 2_train.py primero.")
            return
        if not self._indices_camaras:
            messagebox.showerror("Error", "No se detectaron camaras disponibles.")
            return

        idx_sel = self.combo_cam.current()
        cam_id = self._indices_camaras[idx_sel]

        self.cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"No se pudo abrir la camara {cam_id}.")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.corriendo = True
        self.btn_iniciar.config(state="disabled", bg="#444444", fg="#888888")
        self.btn_detener.config(state="normal", bg="#e74c3c", fg="white")
        self.combo_cam.config(state="disabled")

        self._thread = threading.Thread(target=self._loop_video, daemon=True)
        self._thread.start()

    def _detener(self):
        self.corriendo = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_iniciar.config(state="normal", bg="#27ae60", fg="white")
        self.btn_detener.config(state="disabled", bg="#444444", fg="#888888")
        self.combo_cam.config(state="readonly")
        self._mostrar_placeholder()

    def _loop_video(self):
        prev_t = time.time()
        self._ultimo_frame = None

        while self.corriendo:
            ret, frame = self.cap.read()
            if not ret:
                break

            conf_min = self.conf_var.get()
            frame, conteos = analizar_frame(self.model, frame, conf_min)

            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            self._ultimo_frame = frame.copy()
            self.after(0, self._actualizar_ui, frame, conteos, fps)

    def _actualizar_ui(self, frame, conteos, fps):
        if not self.corriendo and fps is not None:
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img = img.resize((640, 480), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(image=img)
        self.lbl_video.imgtk = imgtk
        self.lbl_video.configure(image=imgtk)

        total = sum(conteos.values())
        self.lbl_total.config(text=str(total))
        for clase, lbl in self.contadores_ui.items():
            lbl.config(text=str(conteos.get(clase, 0)))

        self.lbl_fps.config(text=f"FPS: {fps:.1f}" if fps is not None else "FPS: --")
        self.conteos = conteos

    def _guardar_captura(self):
        if self._ultimo_frame is None:
            messagebox.showinfo("Captura", "No hay imagen para capturar.")
            return
        self.foto_num += 1
        nombre = f"captura_{self.foto_num:03d}.jpg"
        cv2.imwrite(nombre, self._ultimo_frame)
        messagebox.showinfo("Captura guardada", f"Imagen guardada como:\n{nombre}")

    def _cargar_imagen(self):
        if not self.model:
            messagebox.showerror("Error", "El modelo no esta cargado. Ejecuta 2_train.py primero.")
            return

        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen de arroz",
            filetypes=[("Imagenes", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not ruta:
            return

        if self.corriendo:
            self._detener()

        imagen = cv2.imread(ruta)
        if imagen is None:
            messagebox.showerror("Error", "No se pudo cargar la imagen seleccionada.")
            return

        alto, ancho = imagen.shape[:2]
        if ancho > 1920 or alto > 1080:
            escala = min(1920 / ancho, 1080 / alto)
            imagen = cv2.resize(imagen, (0, 0), fx=escala, fy=escala)

        imagen, conteos = analizar_frame(self.model, imagen, self.conf_var.get())
        self._ultimo_frame = imagen.copy()
        self._actualizar_ui(imagen, conteos, None)

    def _mostrar_placeholder(self):
        ph = np.zeros((480, 640, 3), dtype=np.uint8)
        ph[:] = (26, 26, 46)
        cv2.putText(ph, "Sin camara activa", (160, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 120), 2)
        cv2.putText(
            ph,
            "Selecciona camara y presiona INICIAR",
            (60, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (60, 60, 100),
            1,
        )
        rgb = cv2.cvtColor(ph, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.lbl_video.imgtk = imgtk
        self.lbl_video.configure(image=imgtk)

    def _al_cerrar(self):
        self.corriendo = False
        if self.cap:
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()
