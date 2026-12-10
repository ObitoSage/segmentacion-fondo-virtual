"""Demo de fondo virtual en tiempo real. Teclas: q salir, b alternar fondo/desenfoque.

python src/webcam.py --model deeplab
python src/webcam.py --model unet --weights weights/best.pt --background fondo.jpg
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MEAN, STD  # noqa: E402
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deeplab", choices=["unet", "deeplab", "deeplab_ft"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--background", default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--smooth", type=float, default=0.6, help="peso del fotograma actual en el suavizado temporal")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(args.model, args.weights).to(dev).eval()
    mean, std = np.array(MEAN, np.float32), np.array(STD, np.float32)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("No se pudo abrir la cámara. En macOS: Ajustes del Sistema > Privacidad y seguridad > "
                 "Cámara, activa tu terminal (Terminal, VS Code, Warp...), ciérrala por completo (Cmd+Q) y vuelve a abrirla.")
    bg_img = cv2.imread(args.background) if args.background else None
    use_blur = bg_img is None
    prev, t_prev = None, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame, (args.size, args.size)), cv2.COLOR_BGR2RGB)
        x = ((rgb / 255.0 - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]
        with torch.no_grad():
            mask = model(torch.from_numpy(x).to(dev)).sigmoid()[0, 0].cpu().numpy()

        mask = cv2.resize(mask, (w, h))
        prev = mask if prev is None else args.smooth * mask + (1 - args.smooth) * prev
        alpha = cv2.GaussianBlur(prev, (7, 7), 0)[..., None]

        if use_blur or bg_img is None:
            bg = cv2.GaussianBlur(frame, (55, 55), 0)
        else:
            bg = cv2.resize(bg_img, (w, h))
        out = (alpha * frame + (1 - alpha) * bg).astype(np.uint8)

        now = time.perf_counter()
        fps = 1.0 / (now - t_prev)
        t_prev = now
        cv2.putText(out, f"{fps:.0f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Fondo virtual", out)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            use_blur = not use_blur

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
