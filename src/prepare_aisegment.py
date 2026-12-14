"""Convierte AISegment Matting Human al formato del proyecto.

Entrada: la carpeta descargada de Kaggle (laurentmih/aisegmentcom-matting-human-datasets), con
imágenes .jpg bajo carpetas "clip_img" y alfas .png (RGBA) bajo carpetas "matting", emparejadas
por nombre de archivo. El anidamiento exacto no importa: se busca de forma recursiva.

Salida:
    out/train|val|test/images/<id>.jpg
    out/train|val|test/masks/<id>.png   (0 = fondo, 255 = persona)

La división 80/10/10 se hace por sesión fotográfica (prefijo del nombre antes del "-") para que
fotos casi iguales no queden a la vez en entrenamiento y prueba.

python src/prepare_aisegment.py --src /ruta/descarga --out /content/data --max-images 12000
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def index_files(src: Path):
    images, alphas = {}, {}
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        parts = {q.lower() for q in p.parts}
        if p.suffix.lower() in {".jpg", ".jpeg"} and "clip_img" in parts:
            images.setdefault(p.stem, p)
        elif p.suffix.lower() == ".png" and "matting" in parts:
            alphas.setdefault(p.stem, p)
    pairs = {k: (images[k], alphas[k]) for k in images.keys() & alphas.keys()}
    return pairs, len(images), len(alphas)


def convert(job) -> bool:
    stem, img_path, alpha_path, out_dir, long_side = job
    img = cv2.imread(str(img_path))
    alpha = cv2.imread(str(alpha_path), cv2.IMREAD_UNCHANGED)
    if img is None or alpha is None:
        return False  # el dataset tiene algunos archivos dañados
    if alpha.ndim == 3:
        alpha = alpha[..., 3] if alpha.shape[2] == 4 else cv2.cvtColor(alpha, cv2.COLOR_BGR2GRAY)
    if alpha.shape[:2] != img.shape[:2]:
        alpha = cv2.resize(alpha, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = np.where(alpha > 127, 255, 0).astype(np.uint8)
    if mask.mean() < 1:  # sin persona: etiqueta vacía o rota
        return False
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (round(w * s), round(h * s)), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_dir / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(out_dir / "masks" / f"{stem}.png"), mask)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=12000, help="0 = todas (~34 000)")
    ap.add_argument("--long-side", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    pairs, n_img, n_alpha = index_files(Path(args.src))
    print(f"{n_img} imágenes, {n_alpha} alfas, {len(pairs)} pares")
    if not pairs:
        raise SystemExit("No se encontraron pares clip_img/matting. Revisa --src.")

    groups = defaultdict(list)
    for stem in sorted(pairs):
        groups[stem.split("-")[0]].append(stem)
    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    n = len(keys)
    split_keys = {"train": keys[: int(0.8 * n)], "val": keys[int(0.8 * n): int(0.9 * n)], "test": keys[int(0.9 * n):]}

    rng = random.Random(args.seed)
    jobs = []
    for split, ks in split_keys.items():
        stems = [s for k in ks for s in groups[k]]
        if args.max_images:
            limit = {"train": 0.8, "val": 0.1, "test": 0.1}[split] * args.max_images
            rng.shuffle(stems)
            stems = stems[: int(limit)]
        out_dir = Path(args.out) / split
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        jobs += [(s, *pairs[s], out_dir, args.long_side) for s in stems]

    with ProcessPoolExecutor(args.workers) as ex:
        ok = sum(ex.map(convert, jobs, chunksize=64))
    for split in split_keys:
        print(split, len(list((Path(args.out) / split / "images").glob("*.jpg"))), "imágenes")
    print(f"Convertidas {ok} de {len(jobs)}")


if __name__ == "__main__":
    main()
