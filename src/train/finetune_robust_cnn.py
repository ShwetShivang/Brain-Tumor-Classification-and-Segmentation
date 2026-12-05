"""Fine-tune the CNN on training-only image variations."""
import json
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.classification_dataset import BrainTumorClassificationDataset
from src.inference import DEFAULT_CHECKPOINT, Classifier

ROOT = Path(__file__).resolve().parents[2]


def variation_transform(size):
    return A.Compose([
        A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MedianBlur(blur_limit=3),
                 A.ImageCompression(), A.GaussNoise()], p=1),
        A.Resize(size, size),
        A.Normalize(),
        ToTensorV2(),
    ])


@torch.inference_mode()
def metrics(classifier, loader):
    classifier.model.eval()
    predictions, labels = [], []
    for images, targets in loader:
        predictions.extend(classifier.model(images.to(classifier.device)).argmax(1).cpu().tolist())
        labels.extend(targets.tolist())
    return {
        "accuracy": float(np.mean(np.asarray(labels) == predictions)),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "glioma_recall": float(np.mean(np.asarray(predictions)[np.asarray(labels) == 0] == 0)),
    }


def main():
    cv2.setNumThreads(0)
    torch.manual_seed(42)
    classifier = Classifier()
    device = classifier.device
    print(f"Fine-tuning on {device}", flush=True)
    root = ROOT / "data/raw/nickparvar"
    size = classifier.image_size
    dataset = BrainTumorClassificationDataset
    train = dataset(root, image_size=size)
    clean = dataset(root, split="val", image_size=size)
    altered = dataset(root, split="val", image_size=size,
                      transform=variation_transform(size))
    loader = DataLoader(train, batch_size=16, shuffle=True)
    validation = [DataLoader(split, batch_size=32) for split in (clean, altered)]
    weights = train.get_class_weights().sqrt().to(device)
    optimizer = torch.optim.AdamW(classifier.model.parameters(), lr=1e-5, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    output = ROOT / "results/robustness/finetune"
    output.mkdir(parents=True, exist_ok=True)
    config = torch.load(DEFAULT_CHECKPOINT, map_location="cpu", weights_only=True)["config"]
    history = []
    best = float("-inf")
    for epoch in range(4):
        if epoch:
            classifier.model.train()
            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)
                noisy = images + torch.randn_like(images) * (2 / (255 * 0.225))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    logits = classifier.model(torch.cat((images, noisy)))
                    loss = torch.nn.functional.cross_entropy(logits, targets.repeat(2), weight=weights)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        # Repeat the same validation transformations for each checkpoint.
        if hasattr(altered.transform, "set_random_seed"):
            altered.transform.set_random_seed(42)
        np.random.seed(42)
        random.seed(42)
        torch.manual_seed(42)
        clean_metrics, altered_metrics = [metrics(classifier, split) for split in validation]
        row = {"epoch": epoch, "clean": clean_metrics, "augmented": altered_metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        (output / "validation.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = (clean_metrics["macro_f1"] + altered_metrics["macro_f1"]) / 2
        if epoch and score > best:
            best = score
            torch.save({"config": config, "epoch": epoch,
                        "best_val_f1": clean_metrics["macro_f1"],
                        "model_state_dict": classifier.model.state_dict()},
                       output / "cnn_robust_candidate.pth")


if __name__ == "__main__":
    main()
