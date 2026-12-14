# Segmentación de personas para fondo virtual

Proyecto final de Visión por Computadora: segmentar a la persona en la webcam en tiempo real y reemplazar el fondo.
Arquitectura recomendada: U-Net / DeepLabV3, comparada contra SegFormer-B0.

| Modelo (`--model`) | Tipo | Entrenamiento |
|---|---|---|
| `deeplab` | DeepLabV3-MobileNetV3, preentrenado en COCO (clase *person*) | Ninguno: línea base plug-and-play |
| `deeplab_ft` | El mismo DeepLabV3, ajustado a persona/fondo | AISegment |
| `unet` | U-Net con encoder MobileNetV2 (ImageNet) | AISegment |
| `segformer` | SegFormer-B0: Transformer jerárquico + decoder MLP | AISegment |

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
python src/webcam.py --model unet --weights weights/unet_best.pt --background fondo.jpg
```

## Entrenamiento (Google Colab)

Abre `notebooks/train_colab.ipynb` en Colab con GPU. Descarga AISegment desde Kaggle, lo convierte,
entrena los tres modelos y genera la tabla comparativa y las figuras en `MyDrive/fondo_virtual/`.

Equivalente por línea de comandos:

```bash
python src/prepare_aisegment.py --src /ruta/descarga_kaggle --out data --max-images 12000
python src/train.py --model unet --data data --out weights --epochs 20
python src/train.py --model deeplab_ft --data data --out weights --epochs 20 --lr 3e-4
python src/train.py --model segformer --data data --out weights --epochs 20 --lr 3e-4
python src/compare.py --data data --out resultados --models deeplab unet:weights/unet_best.pt \
    deeplab_ft:weights/deeplab_ft_best.pt segformer:weights/segformer_best.pt
```

## Estructura

```
src/prepare_aisegment.py  convierte AISegment a máscaras binarias (división 80/10/10)
src/datasets.py   Dataset y aumentos
src/models.py     U-Net (MobileNetV2), DeepLabV3 y SegFormer-B0
src/train.py      entrenamiento (BCE + Dice), guarda <modelo>_best.pt e history_<modelo>.csv
src/compare.py    tabla comparativa (IoU, Dice, IoU de borde, parámetros, ms) y ejemplos
src/export_onnx.py exportación a ONNX
src/evaluate.py   IoU, Dice y FPS
src/bench.py      velocidad del modelo por dispositivo y resolución
src/webcam.py     demo en tiempo real
notebooks/        entrenamiento en Colab
```
