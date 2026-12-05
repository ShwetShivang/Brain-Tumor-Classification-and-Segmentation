"""Tumor-outline segmentation data in the upload domain (contrast-enhanced T1 slices).

* Positives: Figshare brain-tumor slices (meningioma, glioma, pituitary) with their
  hand-drawn tumor masks, split by **patient** with the same split as FigshareDataset.
* Negatives: Nickparvar no-tumor slices with empty masks, so the model learns to mark
  nothing on healthy scans (Training/notumor split train/val by the duplicate-grouped
  classification split; Testing/notumor is the test set).

Every image gets the exact preprocessing the upload pipeline applies before the U-Net
(``src.pipeline.Runtime.segment``): grayscale, 1-99th percentile scaling of nonzero
pixels, bilinear resize to 256x256, 8-bit quantization. Arrays are cached once in
``data/processed/figshare_seg/<split>_{images,masks,labels}.npy`` and memory-mapped.

Usage (one-time cache):
    python -m src.data.figshare_segmentation
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.segmentation_dataset import default_transform, scale_slice

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/figshare_seg"
FIGSHARE = ROOT / "data/processed/figshare"
NICKPARVAR = ROOT / "data/raw/nickparvar"
LABELS = {"meningioma": 1, "glioma": 2, "pituitary": 3, "notumor": 0}
SIZE = 256


def preprocess(gray, size=SIZE):
    """Pipeline-identical U-Net input: percentile scaling, resize, uint8 quantization."""
    scaled = scale_slice(gray)
    return np.uint8(np.round(np.clip(cv2.resize(scaled, (size, size), interpolation=cv2.INTER_LINEAR), 0, 1) * 255))


def _read_gray(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Could not read {path}")
    return gray


def split_items(split, seed=42):
    """(image path, mask path or None, label) for one split."""
    from src.data.classification_dataset import BrainTumorClassificationDataset
    from src.data.figshare_dataset import FigshareDataset
    items = []
    for path, _ in FigshareDataset(FIGSHARE, split=split, seed=seed).samples:
        items.append((path, path.parent.parent / "masks" / path.name, LABELS[path.parent.parent.name]))
    if split == "test":
        negatives = BrainTumorClassificationDataset(NICKPARVAR, split="test").samples
    else:
        negatives = BrainTumorClassificationDataset(NICKPARVAR, split=split, seed=seed).samples
    notumor = BrainTumorClassificationDataset.class_to_idx["notumor"]
    items += [(path, None, 0) for path, label in negatives if label == notumor]
    return items


def prepare_cache(cache=CACHE, seed=42):
    cache.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        if (cache / f"{split}_labels.npy").is_file():
            continue
        items = split_items(split, seed)
        images = np.zeros((len(items), SIZE, SIZE), np.uint8)
        masks = np.zeros((len(items), SIZE, SIZE), np.uint8)
        labels = np.zeros(len(items), np.int64)
        for i, (image_path, mask_path, label) in enumerate(items):
            images[i] = preprocess(_read_gray(image_path))
            if mask_path is not None:
                mask = (_read_gray(mask_path) > 127).astype(np.uint8)
                masks[i] = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            labels[i] = label
        np.save(cache / f"{split}_images.npy", images)
        np.save(cache / f"{split}_masks.npy", masks)
        np.save(cache / f"{split}_labels.npy", labels)
        (cache / f"{split}_paths.txt").write_text("\n".join(str(p.relative_to(ROOT)) for p, _, _ in items), encoding="utf8")
        print(f"{split}: {len(items)} slices ({int((labels > 0).sum())} tumor, {int((labels == 0).sum())} healthy)", flush=True)
    return cache


class FigshareSegmentationDataset(Dataset):
    def __init__(self, split="train", transform=None, cache=CACHE, seed=42):
        if not (Path(cache) / f"{split}_labels.npy").is_file():
            prepare_cache(Path(cache), seed)
        self.cache, self.split = Path(cache), split
        self.labels = np.load(self.cache / f"{split}_labels.npy")
        self.positive = self.labels > 0
        self.paths = (self.cache / f"{split}_paths.txt").read_text(encoding="utf8").splitlines()
        self.transform = transform or default_transform(split, SIZE)
        self._arrays = None

    def __len__(self):
        return len(self.labels)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __getitem__(self, idx):
        if self._arrays is None:  # opened lazily in each worker
            self._arrays = (np.load(self.cache / f"{self.split}_images.npy", mmap_mode="r"),
                            np.load(self.cache / f"{self.split}_masks.npy", mmap_mode="r"))
        images, masks = self._arrays
        out = self.transform(image=np.asarray(images[idx], dtype=np.float32) / 255, mask=np.array(masks[idx]))
        image, mask = out["image"], out["mask"]
        if image.ndim == 2:
            image = image.unsqueeze(0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        return image.float(), mask.float()


if __name__ == "__main__":
    prepare_cache()
