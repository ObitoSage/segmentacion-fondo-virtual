"""Dataset de imágenes + máscaras binarias con aumentos (Albumentations)."""
from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def train_transforms(size: int = 256) -> A.Compose:
    return A.Compose([
        A.RandomResizedCrop(size=(size, size), scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.ColorJitter(0.3, 0.3, 0.3, 0.05, p=0.7),
        A.OneOf([A.GaussianBlur(), A.MotionBlur(), A.GaussNoise()], p=0.3),
        A.Normalize(MEAN, STD),
    ])


def eval_transforms(size: int = 256) -> A.Compose:
    return A.Compose([A.Resize(size, size), A.Normalize(MEAN, STD)])


class PersonSegDataset(Dataset):
    """Lee root/images/*.jpg|png y root/masks/<mismo nombre>.png (0 fondo, >127 persona)."""

    def __init__(self, root: str | Path, transform: A.Compose, backgrounds: str | Path | None = None):
        root = Path(root)
        self.images = sorted(p for p in (root / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        self.mask_dir = root / "masks"
        self.transform = transform
        self.backgrounds = sorted(Path(backgrounds).glob("*")) if backgrounds else []

    def __len__(self) -> int:
        return len(self.images)

    def _swap_background(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Pega la persona sobre un fondo aleatorio (aumento clave para no memorizar fondos)."""
        bg = cv2.imread(str(np.random.choice(self.backgrounds)))
        bg = cv2.cvtColor(cv2.resize(bg, (img.shape[1], img.shape[0])), cv2.COLOR_BGR2RGB)
        a = (mask[..., None] > 0).astype(np.float32)
        return (a * img + (1 - a) * bg).astype(np.uint8)

    def __getitem__(self, i: int):
        img = cv2.cvtColor(cv2.imread(str(self.images[i])), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(self.mask_dir / (self.images[i].stem + ".png")), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)
        if self.backgrounds and np.random.rand() < 0.5:
            img = self._swap_background(img, mask)
        out = self.transform(image=img, mask=mask)
        x = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
        y = torch.from_numpy(out["mask"][None]).float()
        return x, y
