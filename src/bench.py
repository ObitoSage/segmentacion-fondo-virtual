"""Mide la velocidad del modelo (sin cámara) en cada dispositivo y resolución.

python src/bench.py --model deeplab
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model  # noqa: E402


def bench(model, dev: str, size: int, n: int = 30) -> float:
    x = torch.randn(1, 3, size, size, device=dev)
    with torch.no_grad():
        for _ in range(5):
            model(x).sigmoid().cpu()
        t0 = time.perf_counter()
        for _ in range(n):
            model(x).sigmoid().cpu()  # .cpu() incluye la copia de vuelta, como en la webcam
    return (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deeplab", choices=["unet", "deeplab", "deeplab_ft", "segformer"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--sizes", default="160,192,256")
    args = ap.parse_args()

    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    print(f"{'dispositivo':<12}{'entrada':<10}{'ms':>8}{'FPS máx':>10}")
    for dev in devs:
        model = build_model(args.model, args.weights).to(dev).eval()
        for s in map(int, args.sizes.split(",")):
            ms = bench(model, dev, s)
            print(f"{dev:<12}{s:<10}{ms:>8.1f}{1000 / ms:>10.0f}")


if __name__ == "__main__":
    main()
