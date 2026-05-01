# RiceLab Arroz

Proyecto web en Python para registrar arroceros y guardar pruebas de clasificacion
de granos de arroz a partir de imagenes.

## Clases

- `sano`
- `quebrado`
- `tiza`

## Como funciona

El sistema usa la misma logica del detector en Python:

- OpenCV localiza candidatos a grano en la imagen
- cada recorte se clasifica con `modelo_arroz.pt`
- se dibujan cajas, se cuentan clases y se guarda la imagen procesada

## Archivos principales

- `webapp.py`: aplicacion web Flask con login, SQLite, arroceros y pruebas
- `detector_core.py`: motor compartido de analisis de imagen
- `2_train.py`: entrenamiento del clasificador YOLO
- `modelo_arroz.pt`: modelo entrenado para las clases de arroz

## Ejecutar

```bash
pip install -r requirements.txt
python webapp.py
```

Luego abre:

```text
http://127.0.0.1:5000
```

## Acceso inicial

- usuario: `admin`
- clave: `admin123`

## Flujo web

1. Iniciar sesion.
2. Registrar un arrocero.
3. Entrar al arrocero.
4. Crear una nueva prueba.
5. Subir una imagen.
6. Revisar conteo, historial e imagen procesada.
