"""Shared helpers for evaluation scripts: checkpoint loading and test-set scoring.

Every script that reports a metric computes it here from a real checkpoint and real
images. A missing checkpoint or dataset raises ``MissingArtifact``; no script
substitutes placeholder numbers.
"""
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]


class MissingArtifact(SystemExit):
    """Raised (as a clean CLI exit) when a required checkpoint or dataset is absent."""

    def __init__(self, message):
        super().__init__(f"Not evaluated: {message}")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def base_config():
    return yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf8"))


def require(path, what):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise MissingArtifact(f"{what} not found at {path}")
    return path


def load_classifier(checkpoint, model_type, dev=None):
    """Load a trained CNN or ViT classifier checkpoint written by src.train.*."""
    dev = dev or device()
    checkpoint = require(checkpoint, f"{model_type.upper()} checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {}).get("model", {})
    if model_type == "cnn":
        from src.models.cnn import BrainTumorCNN
        model = BrainTumorCNN(model_name=cfg.get("name", "efficientnet_b0"), num_classes=cfg.get("num_classes", 4),
                              pretrained=False, dropout=cfg.get("dropout", 0.3))
    elif model_type == "vit":
        from src.models.vit import BrainTumorViT
        model = BrainTumorViT(model_name=cfg.get("name", "vit_base_patch16_224"), num_classes=cfg.get("num_classes", 4),
                              pretrained=False, dropout=cfg.get("dropout", 0.1))
    else:
        raise ValueError(f"Unknown model type {model_type}")
    model.load_state_dict(saved["model_state_dict"])
    return model.to(dev).eval(), saved


@torch.no_grad()
def predict(model, loader, dev=None):
    """Return (targets, predictions, probabilities, ms per image) over a DataLoader."""
    dev = dev or next(model.parameters()).device
    targets, preds, probs = [], [], []
    start, n = time.perf_counter(), 0
    for inputs, labels in loader:
        logits = model(inputs.to(dev)).float()
        p = logits.softmax(1).cpu().numpy()
        probs.append(p)
        preds.extend(p.argmax(1).tolist())
        targets.extend(labels.tolist())
        n += len(labels)
    ms = (time.perf_counter() - start) * 1e3 / max(n, 1)
    return np.asarray(targets), np.asarray(preds), np.concatenate(probs) if probs else np.zeros((0, 0)), ms


def classification_metrics(targets, preds, classes):
    labels = list(range(len(classes)))
    return {
        "num_samples": int(len(targets)),
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_f1": float(f1_score(targets, preds, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(targets, preds, average="weighted", labels=labels, zero_division=0)),
        "per_class_f1": dict(zip(classes, map(float, f1_score(targets, preds, average=None, labels=labels,
                                                              zero_division=0)))),
        "confusion_matrix": confusion_matrix(targets, preds, labels=labels).tolist(),
    }


def nickparvar_test(image_size=None, **kwargs):
    """Nickparvar Testing split with its Training near-duplicate flags."""
    from src.data.classification_dataset import BrainTumorClassificationDataset
    cfg = base_config()["datasets"]["nickparvar"]
    root = require(cfg.get("raw_dir", "data/raw/nickparvar"), "Nickparvar dataset")
    dataset = BrainTumorClassificationDataset(root, split="test", image_size=image_size or cfg.get("image_size", 224),
                                              dedup_radius=cfg.get("dedup_hamming_radius", 2), **kwargs)
    if not len(dataset):
        raise MissingArtifact(f"no images under {root / 'Testing'}")
    return dataset, dataset.train_near_duplicate_flags()
