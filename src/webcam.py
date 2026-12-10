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
    ap.add_argument("--size", type=int, default=256, help="resolución de entrada del modelo (menor = más rápido)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--smooth", type=float, default=0.75,
                    help="peso del fotograma actual en el suavizado temporal (1 = sin suavizado, menos retraso)")
    args = ap.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(args.model, args.weights).to(dev).eval()
    mean = np.array(MEAN, np.float32) * 255
    inv_std = 1.0 / (np.array(STD, np.float32) * 255)
    print(f"Modelo {args.model} en {dev}, entrada {args.size}x{args.size}")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("No se pudo abrir la cámara. En macOS: Ajustes del Sistema > Privacidad y seguridad > "
                 "Cámara, activa tu terminal (Terminal, VS Code, Warp...), ciérrala por completo (Cmd+Q) y vuelve a abrirla.")
    bg_img = cv2.imread(args.background) if args.background else None
    use_blur = bg_img is None
    bg_resized = None
    prev = None
    fps, t_prev, infer_ms = 0.0, time.perf_counter(), 0.0
    times = {"captura": 0.0, "modelo": 0.0, "post": 0.0, "pantalla": 0.0}
    n_frames = 0

    def tick(name: str, t_start: float) -> float:
        now_ = time.perf_counter()
        times[name] = 0.9 * times[name] + 0.1 * (now_ - t_start) * 1000
        return now_

    while True:
        t = time.perf_counter()
        ok, frame = cap.read()
        t = tick("captura", t)
        if not ok:
            break
        h, w = frame.shape[:2]

        # 1. Preproceso a baja resolución (float32 para no gastar tiempo en float64)
        rgb = cv2.cvtColor(cv2.resize(frame, (args.size, args.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) - mean) * inv_std).transpose(2, 0, 1)[None]

        # 2. Inferencia
        t0 = time.perf_counter()
        with torch.no_grad():
            mask = model(torch.from_numpy(np.ascontiguousarray(x)).to(dev)).sigmoid()[0, 0].cpu().numpy()
        infer_ms = 0.9 * infer_ms + 0.1 * (time.perf_counter() - t0) * 1000
        t = tick("modelo", t)

        # 3. Suavizado temporal y del borde a baja resolución (barato), luego escalar
        prev = mask if prev is None else args.smooth * mask + (1 - args.smooth) * prev
        alpha_small = cv2.GaussianBlur(prev, (5, 5), 0)
        alpha = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)

        # 4. Fondo: el desenfoque se hace a 1/4 de resolución y se escala (como Google Meet)
        if use_blur or bg_img is None:
            small = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(cv2.GaussianBlur(small, (15, 15), 0), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            if bg_resized is None or bg_resized.shape[:2] != (h, w):
                bg_resized = cv2.resize(bg_img, (w, h))
            bg = bg_resized

        # 5. Composición alfa optimizada de OpenCV
        out = cv2.blendLinear(frame, bg, alpha, 1.0 - alpha)

        t = tick("post", t)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(out, f"{fps:.0f} FPS | modelo {infer_ms:.0f} ms", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Fondo virtual", out)
        key = cv2.waitKey(1) & 0xFF
        tick("pantalla", t)
        n_frames += 1
        if n_frames % 30 == 0:
            print("ms por etapa: " + ", ".join(f"{k} {v:.1f}" for k, v in times.items()) + f"  -> {fps:.0f} FPS")
        if key == ord("q"):
            break
        if key == ord("b"):
            use_blur = not use_blur

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
