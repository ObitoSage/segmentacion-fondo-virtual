"""Evalúa IoU, Dice y FPS del modelo sobre data/test."""
import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import PersonSegDataset, eval_transforms  # noqa: E402
from metrics import iou_dice  # noqa: E402
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="unet", choices=["unet", "deeplab", "deeplab_ft", "segformer"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.model, args.weights).to(dev).eval()
    ds = PersonSegDataset(Path(args.data) / "test", eval_transforms(args.size))
    ious, dices = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=8):
            i, d = iou_dice(model(x.to(dev)), y.to(dev))
            ious.append(i)
            dices.append(d)
        x = torch.randn(1, 3, args.size, args.size, device=dev)
        for _ in range(10):
            model(x)
        t0 = time.perf_counter()
        for _ in range(100):
            model(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100 * 1000
    print(f"IoU={sum(ious)/len(ious):.4f}  Dice={sum(dices)/len(dices):.4f}  "
          f"inferencia={ms:.1f} ms ({1000/ms:.0f} FPS) en {dev}")


if __name__ == "__main__":
    main()
