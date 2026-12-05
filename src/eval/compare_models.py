"""Phase 4: compare the trained CNN and ViT checkpoints on the same Nickparvar test images.

Both checkpoints are required. Metrics are reported on the full Testing split and on
the subset without exact or near-duplicates in Training (the unseen-slice estimate).

Usage:
    python -m src.eval.compare_models --cnn-checkpoint checkpoints/cnn_best.pth \
        --vit-checkpoint checkpoints/vit_best.pth
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from torch.utils.data import DataLoader

from src.eval.common import ROOT, classification_metrics, device, load_classifier, nickparvar_test, predict


def run_comparison(args):
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    models = {"CNN": load_classifier(args.cnn_checkpoint, "cnn", dev)[0],
              "ViT": load_classifier(args.vit_checkpoint, "vit", dev)[0]}
    dataset, duplicate = nickparvar_test()
    classes = list(dataset.class_to_idx)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    rows, results = [], {}
    for name, model in models.items():
        targets, preds, _, ms = predict(model, loader, dev)
        full = classification_metrics(targets, preds, classes)
        unseen = classification_metrics(targets[~duplicate], preds[~duplicate], classes)
        params = sum(p.numel() for p in model.parameters())
        results[name] = {"full_test": full, "without_training_near_duplicates": unseen,
                         "inference_ms_per_image": ms, "device": str(dev), "params": params}
        rows.append({"Model": name, "Accuracy": full["accuracy"], "Macro F1": full["macro_f1"],
                     "Accuracy (no train dup)": unseen["accuracy"], "Macro F1 (no train dup)": unseen["macro_f1"],
                     "Inference (ms)": ms, "Params (M)": params / 1e6})

    meta = {"test_images": len(dataset), "with_training_near_duplicate": int(duplicate.sum()),
            "dedup_radius": dataset.dedup_radius}
    (output_dir / "comparison.json").write_text(json.dumps({"meta": meta, "models": results}, indent=2), encoding="utf8")
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "comparison_table.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, name in zip(axes, models):
        sns.heatmap(np.array(results[name]["full_test"]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                    ax=ax, xticklabels=classes, yticklabels=classes)
        ax.set_title(f"{name} confusion matrix (test, n={len(dataset)})")
    plt.savefig(output_dir / "side_by_side_confusion_matrices.png", bbox_inches="tight")
    plt.close()

    x, width = np.arange(len(classes)), 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    for offset, name in ((-width / 2, "CNN"), (width / 2, "ViT")):
        ax.bar(x + offset, [results[name]["full_test"]["per_class_f1"][c] for c in classes], width, label=name)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1 (test)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()
    plt.savefig(output_dir / "per_class_f1_comparison.png", bbox_inches="tight")
    plt.close()
    print(df.to_string(index=False))
    print(f"{meta['with_training_near_duplicate']} of {meta['test_images']} test images have a Training near-duplicate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cnn-checkpoint", default="checkpoints/cnn_best.pth")
    parser.add_argument("--vit-checkpoint", default="checkpoints/vit_best.pth")
    parser.add_argument("--output-dir", default="results/phase4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    run_comparison(parser.parse_args())
