# Datos

Las imágenes no se suben a git. Estructura esperada (local o en Google Drive):

```
data/
├── train/images/*.jpg   train/masks/*.png   (0 = fondo, 255 = persona)
├── val/images/          val/masks/
└── test/images/         test/masks/
```

Fuentes: AISegment Human Matting, Supervisely Person y fotogramas propios de webcam.
