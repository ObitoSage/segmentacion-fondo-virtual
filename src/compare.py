"""Compara varios modelos sobre data/test: IoU, Dice, IoU de borde, parámetros y velocidad.

Genera comparacion.md (tabla para el informe), comparacion.csv y ejemplos_*.jpg
(imagen | verdad | un panel por modelo).

python src/compare.py --data /ruta/data --out resultados \
    --models deeplab unet:weights/unet_best.pt deeplab_ft:weights/deeplab_ft_best.pt segformer:weights/segformer_best.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MEAN, STD, PersonSegDataset, eval_transforms  # noqa: E402
from models import build_model  # noqa: E402

NAMES = {
    "deeplab": "DeepLabV3-MobileNetV3 preentrenado (sin entrenar)",
    "deeplab_ft": "DeepLabV3-MobileNetV3 ajustado",
    "unet": "U-Net + MobileNetV2",
    "segformer": "SegFormer-B0",
}


def boundary(mask: torch.Tensor, width: int = 3) -> torch.Tensor:
    """Franja de `width` píxeles alrededor del contorno (dilatación - erosión)."""
    k = 2 * width + 1
    dil = torch.nn.functional.max_pool2d(mask, k, 1, width)
    ero = -torch.nn.functional.max_pool2d(-mask, k, 1, width)
    return (dil - ero).clamp(0, 1)


@torch.no_grad()
def evaluate(model, loader, dev):
    inter = union = psum = gsum = b_inter = b_union = 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        p = (model(x).sigmoid() > 0.5).float()
        inter += (p * y).sum().item()
        union += ((p + y) > 0).float().sum().item()
        psum += p.sum().item()
        gsum += y.sum().item()
        band = ((boundary(p) + boundary(y)) > 0).float()
        b_inter += (p * y * band).sum().item()
        b_union += (((p + y) > 0).float() * band).sum().item()
    return inter / union, 2 * inter / (psum + gsum), b_inter / max(b_union, 1)


@torch.no_grad()
def speed(model, dev, size, n=50):
    x = torch.randn(1, 3, size, size, device=dev)
    for _ in range(5):
        model(x).sigmoid().cpu()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x).sigmoid().cpu()
    return (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--models", nargs="+", required=True, help="nombre o nombre:ruta_pesos")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = PersonSegDataset(Path(args.data) / "test", eval_transforms(args.size))
    loader = DataLoader(ds, batch_size=16, num_workers=2)
    idx = np.linspace(0, len(ds) - 1, min(args.examples, len(ds))).astype(int)
    mean, std = np.array(MEAN), np.array(STD)
    panels = {i: [] for i in idx}
    for i in idx:
        x, y = ds[i]
        img = ((x.numpy().transpose(1, 2, 0) * std + mean) * 255).clip(0, 255).astype(np.uint8)
        panels[i] += [cv2.cvtColor(img, cv2.COLOR_RGB2BGR), cv2.cvtColor((y[0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]

    rows = []
    for spec in args.models:
        name, _, w = spec.partition(":")
        model = build_model(name, w or None).to(dev).eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        iou, dice, biou = evaluate(model, loader, dev)
        ms = speed(model, dev, args.size)
        rows.append((NAMES.get(name, name), iou, dice, biou, params, ms))
        print(f"{name}: IoU={iou:.4f} Dice={dice:.4f} IoU-borde={biou:.4f} params={params:.1f}M {ms:.1f} ms")
        with torch.no_grad():
            for i in idx:
                x, _ = ds[i]
                m = model(x[None].to(dev)).sigmoid()[0, 0].cpu().numpy()
                panel = cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                cv2.putText(panel, name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                panels[i].append(panel)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    header = "| Modelo | IoU | Dice | IoU de borde | Parámetros (M) | Inferencia (ms) | FPS |\n|---|---|---|---|---|---|---|\n"
    lines = [f"| {n} | {i:.4f} | {d:.4f} | {b:.4f} | {p:.1f} | {ms:.1f} | {1000 / ms:.0f} |" for n, i, d, b, p, ms in rows]
    (out / "comparacion.md").write_text(f"Dispositivo: {dev}, entrada {args.size}x{args.size}, {len(ds)} imágenes de prueba\n\n" + header + "\n".join(lines) + "\n")
    (out / "comparacion.csv").write_text("modelo,iou,dice,iou_borde,params_m,ms\n" + "\n".join(
        f"{n},{i:.5f},{d:.5f},{b:.5f},{p:.3f},{ms:.2f}" for n, i, d, b, p, ms in rows) + "\n")
    for k, i in enumerate(idx):
        cv2.imwrite(str(out / f"ejemplo_{k}.jpg"), np.hstack(panels[i]))
    print((out / "comparacion.md").read_text())


if __name__ == "__main__":
    main()
