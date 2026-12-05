"""Duplicate-grouped splitting keeps near-identical slices out of both sides of a split."""
import numpy as np
from PIL import Image

from src.data import dedup
from src.data.classification_dataset import BrainTumorClassificationDataset


def blob(seed, size=96):
    rng = np.random.default_rng(seed)
    return (rng.random((size, size)) * 255).astype(np.uint8)


def write(path, gray, quality=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if quality:
        Image.fromarray(gray).save(path, quality=quality)
    else:
        Image.fromarray(gray).save(path)


def make_dataset(root):
    # 20 distinct Training images per class; every image also has a JPEG re-encoded twin.
    for c, name in enumerate(BrainTumorClassificationDataset.class_to_idx):
        for i in range(20):
            gray = blob(100 * c + i)
            write(root / "Training" / name / f"{i}.png", gray)
            write(root / "Training" / name / f"{i}_copy.jpg", gray, quality=95)
        write(root / "Testing" / name / "seen.png", blob(100 * c))       # duplicates Training image 0
        write(root / "Testing" / name / "unseen.png", blob(9000 + c))    # new image


def test_group_split_has_no_cross_split_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(dedup, "CACHE", tmp_path / "fp.json")
    monkeypatch.setattr(dedup.fingerprints, "__defaults__", (tmp_path / "fp.json",))
    make_dataset(tmp_path)
    train = BrainTumorClassificationDataset(tmp_path, split="train", val_ratio=0.25)
    val = BrainTumorClassificationDataset(tmp_path, split="val", val_ratio=0.25)
    assert len(train) + len(val) == 160 and len(val) >= 40
    _, train_h = dedup.fingerprints([p for p, _ in train.samples])
    _, val_h = dedup.fingerprints([p for p, _ in val.samples])
    assert dedup.nearest_distance(val_h, train_h).min() > dedup.DEFAULT_RADIUS
    stems = lambda ds: {p.stem.removesuffix("_copy") + p.parent.name for p, _ in ds.samples}  # noqa: E731
    assert not stems(train) & stems(val)


def test_test_split_flags_and_excludes_training_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(dedup.fingerprints, "__defaults__", (tmp_path / "fp.json",))
    make_dataset(tmp_path)
    test = BrainTumorClassificationDataset(tmp_path, split="test")
    flags = dict(zip((p.stem for p, _ in test.samples), test.train_near_duplicate_flags()))
    assert flags == {"seen": True, "unseen": False}
    unseen = BrainTumorClassificationDataset(tmp_path, split="test", exclude_train_near_duplicates=True)
    assert {p.stem for p, _ in unseen.samples} == {"unseen"} and unseen.excluded_near_duplicates == 4
