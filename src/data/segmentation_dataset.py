"""BraTS 2021 2D slice data for the U-Net.

Reading two full NIfTI volumes for every slice is too slow to train on, so
``prepare_cache`` reads each case once and stores its selected axial slices in
``data/processed/brats2021_slices/<case>_{images,masks}.npy`` (uint8, 256x256, memory-mapped
when training) plus ``<case>_meta.npz`` (slice indices and positive flags):

* every slice whose tumor fraction exceeds ``min_tumor_fraction`` (positives);
* tumor-free slices with substantial brain tissue, ``negative_ratio`` per positive
  (negatives), so the model learns not to mark tumor on healthy slices.

Images are rotated to the usual radiological view (np.rot90) and scaled per slice
with the 1st-99th percentile of nonzero voxels, the same scaling the upload
pipeline applies to a single slice (src.pipeline.Runtime.segment).

Usage (one-time cache):
    python -m src.data.segmentation_dataset --workers 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/processed/brats2021_slices"


def scale_slice(image):
    """1st-99th percentile scaling of nonzero pixels to [0, 1] (matches the upload pipeline)."""
    image = image.astype(np.float32)
    nonzero = image[image > 0]
    if nonzero.size < 16:
        return np.zeros_like(image)
    lo, hi = np.percentile(nonzero, [1, 99])
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1)


def case_dirs(root, modality="flair"):
    return sorted(case for case in Path(root).rglob("BraTS2021*") if case.is_dir()
                  and (case / f"{case.name}_{modality}.nii.gz").is_file()
                  and (case / f"{case.name}_seg.nii.gz").is_file())


def _cache_case(job):
    case, modality, size, min_fraction, negative_ratio, out_dir, seed = job
    import nibabel as nib
    out = Path(out_dir) / f"{case.name}_meta.npz"
    if out.is_file():
        return case.name, None
    legacy = Path(out_dir) / f"{case.name}.npz"
    if legacy.is_file():  # convert an earlier compressed cache without re-reading NIfTI
        with np.load(legacy) as data:
            np.save(Path(out_dir) / f"{case.name}_images.npy", data["images"])
            np.save(Path(out_dir) / f"{case.name}_masks.npy", data["masks"])
            np.savez(out, slices=data["slices"], positive=data["positive"])
        legacy.unlink()
        return case.name, None
    image = np.asanyarray(nib.load(str(case / f"{case.name}_{modality}.nii.gz")).dataobj)
    seg = np.asanyarray(nib.load(str(case / f"{case.name}_seg.nii.gz")).dataobj) > 0
    fraction = seg.mean(axis=(0, 1))
    brain = (image > 0).mean(axis=(0, 1))
    positives = np.nonzero(fraction > min_fraction)[0]
    candidates = np.nonzero((fraction == 0) & (brain > 0.15))[0]
    rng = np.random.default_rng(seed + int(case.name.split("_")[-1]))
    n_neg = min(len(candidates), int(round(negative_ratio * max(len(positives), 1))))
    negatives = np.sort(rng.choice(candidates, n_neg, replace=False)) if n_neg else np.array([], int)
    slices = np.concatenate([positives, negatives]).astype(int)
    images = np.zeros((len(slices), size, size), np.uint8)
    masks = np.zeros((len(slices), size, size), np.uint8)
    for i, z in enumerate(slices):
        img = np.rot90(scale_slice(image[:, :, z]))
        msk = np.rot90(seg[:, :, z]).astype(np.uint8)
        images[i] = np.uint8(np.round(cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR) * 255))
        masks[i] = cv2.resize(msk, (size, size), interpolation=cv2.INTER_NEAREST)
    np.save(Path(out_dir) / f"{case.name}_images.npy", images)
    np.save(Path(out_dir) / f"{case.name}_masks.npy", masks)
    np.savez(out, slices=slices, positive=np.isin(slices, positives))
    return case.name, (len(positives), n_neg)


def prepare_cache(root, out_dir=CACHE, modality="flair", size=256, min_tumor_fraction=0.001,
                  negative_ratio=0.3, workers=4, seed=42):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(c, modality, size, min_tumor_fraction, negative_ratio, str(out_dir), seed) for c in case_dirs(root, modality)]
    if not jobs:
        raise FileNotFoundError(f"No BraTS2021 cases with {modality} and seg under {root}")
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, counts in pool.map(_cache_case, jobs, chunksize=4):
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"cached {done}/{len(jobs)} cases", flush=True)
    return out_dir


def default_transform(split, size):
    if split == "train":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(rotate=(-20, 20), scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
            A.ElasticTransform(alpha=20, sigma=5, p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            ToTensorV2(),
        ])
    return A.Compose([ToTensorV2()])


class BraTSSegmentationDataset(Dataset):
    """Cached 2D FLAIR slices with binary whole-tumor masks, split by case."""

    def __init__(self, root_dir, split: str = "train", transform: Optional[Callable] = None, image_size: int = 256,
                 modality: str = "flair", min_tumor_fraction: float = 0.001, val_ratio: float = 0.2,
                 negative_ratio: float = 0.3, seed: int = 42, cache_dir=CACHE, prepare_workers: int = 4,
                 include_negatives: bool = True):
        if split not in ("train", "val"):
            raise ValueError("Split must be 'train' or 'val'")
        cache_dir = Path(cache_dir)
        cases = case_dirs(root_dir, modality)
        if any(not (cache_dir / f"{c.name}_meta.npz").is_file() for c in cases):
            prepare_cache(root_dir, cache_dir, modality, image_size, min_tumor_fraction, negative_ratio,
                          prepare_workers, seed)
        order = np.random.RandomState(seed).permutation(len(cases))
        n_val = int(round(len(cases) * val_ratio))
        chosen = order[:n_val] if split == "val" else order[n_val:]
        self.case_dirs = [cases[i] for i in sorted(chosen)]
        self.cache_dir = cache_dir
        self.split, self.transform = split, transform or default_transform(split, image_size)
        index, positive = [], []
        for c, case in enumerate(self.case_dirs):
            with np.load(cache_dir / f"{case.name}_meta.npz") as meta:
                flags = meta["positive"]
            for i in range(len(flags)):
                if include_negatives or flags[i]:
                    index.append((c, i))
                    positive.append(bool(flags[i]))
        self.index = np.asarray(index, dtype=np.int64).reshape(-1, 2)
        self.positive = np.asarray(positive, dtype=bool)
        self._maps = {}  # per-process memory maps, opened lazily (safe with spawned workers)

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_maps"] = {}
        return state

    def _arrays(self, c):
        if c not in self._maps:
            name = self.case_dirs[c].name
            self._maps[c] = (np.load(self.cache_dir / f"{name}_images.npy", mmap_mode="r"),
                             np.load(self.cache_dir / f"{name}_masks.npy", mmap_mode="r"))
        return self._maps[c]

    def __getitem__(self, idx):
        c, i = self.index[idx]
        images, masks = self._arrays(int(c))
        out = self.transform(image=np.asarray(images[i], dtype=np.float32) / 255, mask=np.array(masks[i]))
        image, mask = out["image"], out["mask"]
        if image.ndim == 2:
            image = image.unsqueeze(0)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        return image.float(), mask.float()


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    base = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf8"))["datasets"]["brats2021"]
    seg_cfg = yaml.safe_load((ROOT / "configs/unet_segmentation.yaml").read_text(encoding="utf8")).get("data", {})
    prepare_cache(ROOT / base["raw_dir"], modality=base.get("primary_modality", "flair"), size=base.get("image_size", 256),
                  min_tumor_fraction=seg_cfg.get("min_tumor_fraction", 0.001),
                  negative_ratio=seg_cfg.get("negative_ratio", 0.3), workers=args.workers)
