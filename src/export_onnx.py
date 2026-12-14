"""Exporta un modelo entrenado a ONNX (para ONNX Runtime u OpenVINO).

python src/export_onnx.py --model unet --weights weights/best.pt --out weights/unet.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unet", choices=["unet", "deeplab", "deeplab_ft", "segformer"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = build_model(args.model, args.weights).eval()
    x = torch.randn(1, 3, args.size, args.size)
    torch.onnx.export(model, x, args.out, input_names=["image"], output_names=["logit"], opset_version=17, dynamo=False)
    print("Exportado a", args.out)


if __name__ == "__main__":
    main()
