"""Phase 6: cross-dataset transfer of the Nickparvar CNN to the Figshare dataset.

1. Zero-shot: the 4-class Nickparvar CNN scores the Figshare test split. Figshare
   has only tumor classes, so the prediction is the argmax over glioma, meningioma
   and pituitary; the share of slices the CNN would have called "notumor" is reported.
2. Fine-tuned: a copy of the CNN is fine-tuned on ``--finetune-ratio`` of the
   Figshare train split for ``--finetune-epochs`` epochs, then scored again.

Caveat measured by this script: Nickparvar was assembled partly from Figshare, so
Figshare test slices with an exact or near-duplicate in Nickparvar Training are
counted and scored separately. Only the subset without them measures transfer.

Requires the converted Figshare PNGs (python data/convert_mat_to_png.py).

Usage:
    python -m src.adapt.domain_adaptation --checkpoint checkpoints/cnn_best.pth
"""
import argparse
import copy
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dedup import fingerprints, nearest_distance
from src.eval.common import ROOT, MissingArtifact, base_config, classification_metrics, device, load_classifier, require

FIGSHARE_CLASSES = ["meningioma", "glioma", "pituitary"]   # FigshareDataset label order
NICKPARVAR = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
TO_NICKPARVAR = torch.tensor([NICKPARVAR[c] for c in FIGSHARE_CLASSES])


@torch.no_grad()
def score(model, loader, dev):
    model.eval()
    targets, preds, notumor = [], [], []
    for images, labels in loader:
        logits = model(images.to(dev)).float().cpu()
        notumor += (logits.argmax(1) == NICKPARVAR["notumor"]).tolist()
        preds += logits[:, TO_NICKPARVAR].argmax(1).tolist()  # restricted to Figshare's three classes
        targets += labels.tolist()
    return np.asarray(targets), np.asarray(preds), float(np.mean(notumor))


def fine_tune(model, loader, epochs, lr, dev):
    model = copy.deepcopy(model).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        total = 0.0
        for images, labels in loader:
            loss = torch.nn.functional.cross_entropy(model(images.to(dev)), TO_NICKPARVAR[labels].to(dev))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"fine-tune epoch {epoch + 1}/{epochs} loss {total / max(len(loader), 1):.4f}", flush=True)
    return model.eval()


def domain_adaptation(args):
    from src.data.figshare_dataset import FigshareDataset
    from src.data.classification_dataset import BrainTumorClassificationDataset
    dev = device()
    torch.manual_seed(args.seed)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_classifier(args.checkpoint, "cnn", dev)
    cfg = base_config()["datasets"]
    fig_root = require(cfg["figshare"].get("processed_dir", "data/processed/figshare"),
                       "converted Figshare PNGs (run python data/convert_mat_to_png.py)")
    train = FigshareDataset(fig_root, split="train", seed=args.seed)
    test = FigshareDataset(fig_root, split="test", seed=args.seed)
    if not len(train) or not len(test):
        raise MissingArtifact(f"no Figshare PNGs under {fig_root}/<class>/images")

    # Overlap with the classifier's own training data.
    radius = cfg["nickparvar"].get("dedup_hamming_radius", 2)
    nick_train = BrainTumorClassificationDataset(ROOT / cfg["nickparvar"]["raw_dir"], split="train",
                                                 group_split=False, val_ratio=0)
    nick_shas, nick_hashes = fingerprints([p for p, _ in nick_train.samples])
    test_shas, test_hashes = fingerprints([p for p, _ in test.samples])
    overlap = np.array([s in set(nick_shas) or d <= radius
                        for s, d in zip(test_shas, nearest_distance(test_hashes, nick_hashes))])

    n_ft = max(1, int(round(args.finetune_ratio * len(train))))
    ft_idx = np.random.default_rng(args.seed).choice(len(train), n_ft, replace=False)
    ft_loader = DataLoader(Subset(train, ft_idx.tolist()), batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    stages = {"Zero-shot": model}
    stages["Fine-tuned"] = fine_tune(model, ft_loader, args.finetune_epochs, args.lr, dev)
    results, rows = {}, []
    for stage, m in stages.items():
        targets, preds, notumor = score(m, test_loader, dev)
        results[stage] = {"full_test": classification_metrics(targets, preds, FIGSHARE_CLASSES),
                          "without_nickparvar_training_overlap":
                              classification_metrics(targets[~overlap], preds[~overlap], FIGSHARE_CLASSES)
                              if (~overlap).any() else None,
                          "share_predicted_notumor_4class": notumor}
        unseen = results[stage]["without_nickparvar_training_overlap"]
        rows.append({"Stage": stage, "Accuracy": results[stage]["full_test"]["accuracy"],
                     "Macro F1": results[stage]["full_test"]["macro_f1"],
                     "Accuracy (no overlap)": unseen["accuracy"] if unseen else None,
                     "Predicted notumor (4-class)": notumor})

    meta = {"checkpoint": args.checkpoint, "figshare_train": len(train), "figshare_test": len(test),
            "finetune_images": n_ft, "finetune_epochs": args.finetune_epochs, "lr": args.lr,
            "test_with_nickparvar_training_overlap": int(overlap.sum()), "dedup_radius": radius}
    (output_dir / "domain_adaptation_results.json").write_text(json.dumps({"meta": meta, "results": results},
                                                                          indent=2), encoding="utf8")
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "domain_adaptation_results.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(x="Stage", y="Accuracy", data=df)
    plt.title(f"Figshare test accuracy (n={len(test)})")
    plt.savefig(output_dir / "domain_adaptation_comparison.png")
    plt.close()
    for stage, name in (("Zero-shot", "before"), ("Fine-tuned", "after")):
        plt.figure(figsize=(6, 5))
        sns.heatmap(np.array(results[stage]["full_test"]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                    xticklabels=FIGSHARE_CLASSES, yticklabels=FIGSHARE_CLASSES)
        plt.title(f"{stage} confusion matrix")
        plt.savefig(output_dir / f"confusion_matrix_{name}.png")
        plt.close()
    print(df.to_string(index=False))
    print(f"{meta['test_with_nickparvar_training_overlap']} of {len(test)} Figshare test slices "
          f"also appear (near-)identically in Nickparvar Training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/cnn_best.pth")
    parser.add_argument("--output-dir", default="results/phase6")
    parser.add_argument("--finetune-ratio", type=float, default=0.2)
    parser.add_argument("--finetune-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    domain_adaptation(parser.parse_args())
