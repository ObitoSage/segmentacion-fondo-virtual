Dispositivo: cuda (NVIDIA T4), entrada 256x256, 1200 imágenes de prueba (AISegment), 15 épocas

| Modelo | IoU | Dice | IoU de borde | Parámetros (M) | Inferencia (ms) | FPS |
|---|---|---|---|---|---|---|
| U-Net + MobileNetV2 | 0.9804 | 0.9901 | 0.7875 | 6.6 | 6.9 | 145 |
| SegFormer-B0 | 0.9791 | 0.9894 | 0.7709 | 3.7 | 11.0 | 91 |
| DeepLabV3-MobileNetV3 ajustado | 0.9761 | 0.9879 | 0.7407 | 11.0 | 8.6 | 117 |
| DeepLabV3-MobileNetV3 preentrenado (sin entrenar) | 0.9242 | 0.9606 | 0.5292 | 11.0 | 8.7 | 115 |
