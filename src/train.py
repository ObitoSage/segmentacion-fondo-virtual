"""Entrenamiento. Ejemplo:
python src/train.py --data /content/drive/MyDrive/fondo_virtual/data --out /content/drive/MyDrive/fondo_virtual/weights
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import PersonSegDataset, eval_transforms, train_transforms  # noqa: E402
from metrics import BCEDiceLoss, iou_dice  # noqa: E402
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="unet", choices=["unet", "deeplab_ft", "segformer"])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backgrounds", default=None, help="carpeta de fondos para el aumento de cambio de fondo")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="no descargar pesos de ImageNet (solo pruebas)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tr = PersonSegDataset(Path(args.data) / "train", train_transforms(args.size), args.backgrounds)
    va = PersonSegDataset(Path(args.data) / "val", eval_transforms(args.size))
    tl = DataLoader(tr, args.batch, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    vl = DataLoader(va, args.batch, num_workers=2)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(dev)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = BCEDiceLoss()
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    best = 0.0
    hist = out / f"history_{args.model}.csv"
    if not args.resume or not hist.exists():
        hist.write_text("epoch,train_loss,val_iou,val_dice\n")
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tqdm(tl, desc=f"época {ep}"):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        ious, dices = [], []
        with torch.no_grad():
            for x, y in vl:
                i, d = iou_dice(model(x.to(dev)), y.to(dev))
                ious.append(i)
                dices.append(d)
        iou, dice = sum(ious) / len(ious), sum(dices) / len(dices)
        print(f"época {ep}: loss={loss.item():.4f} IoU={iou:.4f} Dice={dice:.4f}")
        with hist.open("a") as f:
            f.write(f"{ep},{loss.item():.5f},{iou:.5f},{dice:.5f}\n")
        torch.save(model.state_dict(), out / f"{args.model}_last.pt")  # cada época, por si Colab corta
        if iou > best:
            best = iou
            torch.save(model.state_dict(), out / f"{args.model}_best.pt")
            print(f"  nuevo mejor IoU: {best:.4f}")


if __name__ == "__main__":
    main()
