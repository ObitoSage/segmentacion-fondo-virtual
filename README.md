# Segmentación de personas para fondo virtual

Proyecto final de Visión por Computadora: segmentar a la persona en la webcam en tiempo real y reemplazar el fondo.
Arquitectura: U-Net / DeepLabV3.

## Flujo de trabajo

- **Local:** se escribe el código en `src/` y se corre la demo de webcam.
- **Google Colab (GPU):** `notebooks/train_colab.ipynb` clona este repo y entrena; datos y pesos viven en Google Drive.
- **Pesos:** se descargan de Drive a `weights/` (no se suben a git).

## Uso local

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Línea base sin entrenar (DeepLabV3 preentrenado, clase "person")
python src/webcam.py --model deeplab

# Con el modelo propio entrenado
python src/webcam.py --model unet --weights weights/best.pt --background fondo.jpg
```

## Entrenamiento

```bash
python src/train.py --data /ruta/a/data --out /ruta/a/weights --epochs 30
python src/evaluate.py --data /ruta/a/data --weights /ruta/a/weights/best.pt
```

## Estructura

```
src/datasets.py   Dataset y aumentos
src/models.py     U-Net (MobileNetV2) y DeepLabV3
src/train.py      entrenamiento (BCE + Dice)
src/evaluate.py   IoU, Dice y FPS
src/bench.py      velocidad del modelo por dispositivo y resolución
src/webcam.py     demo en tiempo real
notebooks/        entrenamiento en Colab
```
