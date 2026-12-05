"""Phase 5: measure whether synthetic augmentation changed classifier performance.

Compares two trained CNN checkpoints on identical Nickparvar test images: one trained
without synthetic images (original) and one trained with them (augmented). Both
checkpoints must exist. This repository does not yet contain a training run that adds
GAN/VAE/DDPM samples to the classifier's training data, so produce the augmented
checkpoint first; until then this script exits with "Not evaluated".

The minority class is the class with the fewest Training images. The report includes
the full test split and the subset without Training near-duplicates.

Usage:
    python -m src.eval.evaluate_augmentation --original-checkpoint checkpoints/cnn_best.pth \
        --augmented-checkpoint checkpoints/cnn_augmented_best.pth
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.eval.common import ROOT, base_config, classification_metrics, device, load_classifier, nickparvar_test, predict


def minority_metrics(targets, preds, k):
    p, r, f, _ = precision_recall_fscore_support(targets == k, preds == k, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def evaluate_augmentation(args):
    from src.data.classification_dataset import BrainTumorClassificationDataset
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    models = {"Original": load_classifier(args.original_checkpoint, "cnn", dev)[0],
              "Augmented": load_classifier(args.augmented_checkpoint, "cnn", dev)[0]}
    dataset, duplicate = nickparvar_test()
    classes = list(dataset.class_to_idx)
    cfg = base_config()["datasets"]["nickparvar"]
    counts = BrainTumorClassificationDataset(ROOT / cfg["raw_dir"], split="train", group_split=False,
                                             val_ratio=0).get_sample_count_per_class()
    minority = min(counts, key=counts.get)
    k = classes.index(minority)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    results = {}
    for name, model in models.items():
        targets, preds, _, _ = predict(model, loader, dev)
        results[name] = {}
        for subset, mask in (("full_test", np.ones(len(targets), bool)),
                             ("without_training_near_duplicates", ~duplicate)):
            results[name][subset] = {**classification_metrics(targets[mask], preds[mask], classes),
                                     "minority": minority_metrics(targets[mask], preds[mask], k)}

    rows = []
    for subset in ("full_test", "without_training_near_duplicates"):
        for metric, get in (("Accuracy", lambda m: m["accuracy"]), ("Macro F1", lambda m: m["macro_f1"]),
                            (f"{minority} precision", lambda m: m["minority"]["precision"]),
                            (f"{minority} recall", lambda m: m["minority"]["recall"]),
                            (f"{minority} F1", lambda m: m["minority"]["f1"])):
            o, a = get(results["Original"][subset]), get(results["Augmented"][subset])
            rows.append({"Subset": subset, "Metric": metric, "Original": o, "Augmented": a, "Difference": a - o})
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "augmentation_impact.csv", index=False)
    (output_dir / "augmentation_impact.json").write_text(json.dumps(
        {"minority_class": minority, "training_counts": counts, "results": results,
         "checkpoints": {"original": args.original_checkpoint, "augmented": args.augmented_checkpoint}},
        indent=2), encoding="utf8")

    full = df[df["Subset"] == "full_test"]
    x, width = np.arange(len(full)), 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, full["Original"], width, label="Original")
    ax.bar(x + width / 2, full["Augmented"], width, label="Augmented")
    ax.set_ylabel("Score")
    ax.set_title(f"Original vs augmented checkpoint (test, n={len(dataset)})")
    ax.set_xticks(x)
    ax.set_xticklabels(full["Metric"], rotation=45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "augmentation_impact.png")
    plt.close()
    print(df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original-checkpoint", default="checkpoints/cnn_best.pth")
    parser.add_argument("--augmented-checkpoint", required=True)
    parser.add_argument("--output-dir", default="results/phase5")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    evaluate_augmentation(parser.parse_args())
