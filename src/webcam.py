"""Demo de fondo virtual en tiempo real. Teclas: q salir, b alternar fondo/desenfoque.

python src/webcam.py --model deeplab
python src/webcam.py --model unet --weights weights/best.pt --background fondo.jpg
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MEAN, STD  # noqa: E402
from models import build_model  # noqa: E402


class MaskWorker(threading.Thread):
    """Corre el modelo en un hilo aparte sobre el fotograma más reciente.

    Así la captura y la pantalla no esperan al modelo: los FPS de video dependen de la etapa
    más lenta y no de la suma de todas (la máscara llega con ~1 fotograma de retraso).
    """

    def __init__(self, model, dev: str, size: int):
        super().__init__(daemon=True)
        self.model, self.dev, self.size = model, dev, size
        self.mean = np.array(MEAN, np.float32) * 255
        self.inv_std = 1.0 / (np.array(STD, np.float32) * 255)
        self.lock = threading.Lock()
        self.new_frame = threading.Event()
        self.frame = None
        self.mask = None
        self.mask_id = 0
        self.infer_ms = 0.0
        self.running = True

    def submit(self, frame: np.ndarray) -> None:
        with self.lock:
            self.frame = frame
        self.new_frame.set()

    def latest(self):
        with self.lock:
            return self.mask, self.mask_id

    @torch.no_grad()
    def predict(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) - self.mean) * self.inv_std).transpose(2, 0, 1)[None]
        x = torch.from_numpy(np.ascontiguousarray(x)).to(self.dev)
        return self.model(x).sigmoid()[0, 0].cpu().numpy()

    def run(self) -> None:
        while self.running:
            if not self.new_frame.wait(timeout=0.5):
                continue
            self.new_frame.clear()
            with self.lock:
                frame = self.frame
            t0 = time.perf_counter()
            mask = self.predict(frame)
            ms = (time.perf_counter() - t0) * 1000
            with self.lock:
                self.mask = mask
                self.mask_id += 1
                self.infer_ms = ms if self.infer_ms == 0 else 0.9 * self.infer_ms + 0.1 * ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deeplab", choices=["unet", "deeplab", "deeplab_ft", "segformer"])
    ap.add_argument("--weights", default=None)
    ap.add_argument("--background", default=None)
    ap.add_argument("--size", type=int, default=256, help="resolución de entrada del modelo (menor = más rápido)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--display-scale", type=float, default=1.0, help="escala de la ventana (0.75 = más rápido)")
    ap.add_argument("--smooth", type=float, default=0.75,
                    help="peso de la máscara nueva en el suavizado temporal (1 = sin suavizado, menos retraso)")
    args = ap.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = build_model(args.model, args.weights).to(dev).eval()
    print(f"Modelo {args.model} en {dev}, entrada {args.size}x{args.size}")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened() or not cap.read()[0]:
        sys.exit("No se pudo abrir la cámara. En macOS: Ajustes del Sistema > Privacidad y seguridad > "
                 "Cámara, activa tu terminal (Terminal, VS Code, Warp...), ciérrala por completo (Cmd+Q) y vuelve a abrirla.")

    worker = MaskWorker(model, dev, args.size)
    worker.start()

    bg_img = cv2.imread(args.background) if args.background else None
    use_blur = bg_img is None
    bg_resized = None
    smoothed, last_id = None, 0
    fps, t_prev = 0.0, time.perf_counter()
    mask_fps, t_mask = 0.0, time.perf_counter()
    times = {"captura": 0.0, "post": 0.0, "pantalla": 0.0}
    n_frames = 0

    def tick(name: str, t_start: float) -> float:
        now_ = time.perf_counter()
        times[name] = 0.9 * times[name] + 0.1 * (now_ - t_start) * 1000
        return now_

    while True:
        t = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        t = tick("captura", t)
        worker.submit(frame)
        h, w = frame.shape[:2]

        mask, mask_id = worker.latest()
        if mask is None:  # el modelo aún no termina su primera máscara
            out = frame
        else:
            if mask_id != last_id:  # suavizado temporal solo cuando llega una máscara nueva
                smoothed = mask if smoothed is None else args.smooth * mask + (1 - args.smooth) * smoothed
                now_m = time.perf_counter()
                mask_fps = 0.9 * mask_fps + 0.1 / max(now_m - t_mask, 1e-6)
                t_mask, last_id = now_m, mask_id
            alpha = cv2.resize(cv2.GaussianBlur(smoothed, (5, 5), 0), (w, h), interpolation=cv2.INTER_LINEAR)

            if use_blur or bg_img is None:
                small = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                bg = cv2.resize(cv2.GaussianBlur(small, (15, 15), 0), (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                if bg_resized is None or bg_resized.shape[:2] != (h, w):
                    bg_resized = cv2.resize(bg_img, (w, h))
                bg = bg_resized
            out = cv2.blendLinear(frame, bg, alpha, 1.0 - alpha)

        if args.display_scale != 1.0:
            out = cv2.resize(out, None, fx=args.display_scale, fy=args.display_scale, interpolation=cv2.INTER_AREA)
        t = tick("post", t)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(out, f"video {fps:.0f} FPS | mascara {mask_fps:.0f} FPS | modelo {worker.infer_ms:.0f} ms",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Fondo virtual", out)
        key = cv2.waitKey(1) & 0xFF
        tick("pantalla", t)
        n_frames += 1
        if n_frames % 30 == 0:
            print("ms por etapa: " + ", ".join(f"{k} {v:.1f}" for k, v in times.items())
                  + f", modelo {worker.infer_ms:.1f} (en paralelo)  -> video {fps:.0f} FPS, mascara {mask_fps:.0f} FPS")
        if key == ord("q"):
            break
        if key == ord("b"):
            use_blur = not use_blur

    worker.running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
