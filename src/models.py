"""Modelos de segmentación persona/fondo."""
from __future__ import annotations

import torch
import torch.nn as nn


def build_unet(encoder: str = "mobilenet_v2", pretrained: bool = True) -> nn.Module:
    """U-Net con encoder preentrenado en ImageNet y 1 canal de salida (logit de persona)."""
    import segmentation_models_pytorch as smp
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        classes=1,
    )


def build_segformer(encoder: str = "mit_b0", pretrained: bool = True) -> nn.Module:
    """SegFormer-B0: encoder Transformer jerárquico (Mix Transformer) + decoder MLP ligero.

    Arquitectura de comparación: atención en lugar de convoluciones, con solo ~3.7 M de parámetros.
    """
    import segmentation_models_pytorch as smp
    return smp.Segformer(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        classes=1,
    )


class DeepLabPerson(nn.Module):
    """DeepLabV3-MobileNetV3 de torchvision preentrenado (COCO con clases VOC).

    Devuelve el logit de la clase "person" (o un logit binario si se ajusta a 1 clase).
    """

    def __init__(self, finetune_binary: bool = False):
        super().__init__()
        from torchvision.models.segmentation import (
            DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large)
        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        self.net = deeplabv3_mobilenet_v3_large(weights=weights)
        self.person_idx = weights.meta["categories"].index("person")
        self.binary = finetune_binary
        if finetune_binary:
            last = self.net.classifier[-1]
            self.net.classifier[-1] = nn.Conv2d(last.in_channels, 1, kernel_size=1)
            self.net.aux_classifier = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)["out"]
        if self.binary:
            return out
        # logit persona vs. resto: log p(person) - log(1 - p(person))
        logp = out.log_softmax(1)
        p_person = logp[:, self.person_idx:self.person_idx + 1]
        p_rest = torch.log1p(-p_person.exp().clamp(max=1 - 1e-6))
        return p_person - p_rest


MODEL_NAMES = ["unet", "deeplab", "deeplab_ft", "segformer"]
TRAINABLE = ["unet", "deeplab_ft", "segformer"]


def build_model(name: str, weights: str | None = None, pretrained: bool = True) -> nn.Module:
    if name == "unet":
        model = build_unet(pretrained=pretrained and weights is None)
    elif name == "segformer":
        model = build_segformer(pretrained=pretrained and weights is None)
    elif name == "deeplab":
        model = DeepLabPerson(finetune_binary=False)
    elif name == "deeplab_ft":
        model = DeepLabPerson(finetune_binary=True)
    else:
        raise ValueError(f"Modelo desconocido: {name}")
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model
