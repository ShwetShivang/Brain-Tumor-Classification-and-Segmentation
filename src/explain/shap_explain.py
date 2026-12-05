"""Phase 3: SHAP attributions for the trained CNN classifier.

Uses ``shap.GradientExplainer`` (expected gradients) with a background drawn from
the Nickparvar training split and explains test-split slices. Attributions are in
the normalized 224x224 input space of the classifier.

Usage:
    python -m src.explain.shap_explain --checkpoint checkpoints/cnn_best.pth --num-samples 8
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.eval.common import ROOT, base_config, device, load_classifier, require

MEAN = np.array((0.485, 0.456, 0.406))
STD = np.array((0.229, 0.224, 0.225))


def to_hwc(values, n_classes):
    """Normalize SHAP output to a list (one per class) of (n, H, W, C) arrays."""
    if isinstance(values, list):
        return [np.moveaxis(np.asarray(v), 1, -1) for v in values]
    values = np.asarray(values)  # (n, C, H, W, classes)
    return [np.moveaxis(values[..., k], 1, -1) for k in range(n_classes)]


def generate_shap(args):
    import shap
    from src.data.classification_dataset import BrainTumorClassificationDataset, evaluation_transform
    dev = device()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model, _ = load_classifier(args.checkpoint, "cnn", dev)
    cfg = base_config()["datasets"]["nickparvar"]
    root = require(cfg.get("raw_dir", "data/raw/nickparvar"), "Nickparvar dataset")
    size = cfg.get("image_size", 224)
    train = BrainTumorClassificationDataset(root, split="train", image_size=size, transform=evaluation_transform(size))
    test = BrainTumorClassificationDataset(root, split="test", image_size=size)
    classes = list(test.class_to_idx)
    rng = np.random.default_rng(args.seed)
    background = torch.stack([train[i][0] for i in rng.choice(len(train), args.num_background, replace=False)]).to(dev)
    picks = rng.choice(len(test), args.num_samples, replace=False)
    images = torch.stack([test[i][0] for i in picks]).to(dev)
    labels = [classes[test[i][1]] for i in picks]

    explainer = shap.GradientExplainer(model, background)
    values = to_hwc(explainer.shap_values(images, nsamples=args.nsamples), len(classes))
    with torch.no_grad():
        probs = model(images).softmax(1).cpu().numpy()
    preds = probs.argmax(1)
    pixels = np.clip(images.permute(0, 2, 3, 1).cpu().numpy() * STD + MEAN, 0, 1)

    summary = []
    for n in range(len(picks)):
        k = int(preds[n])
        attribution = values[k][n].sum(-1)  # sum over RGB channels
        limit = np.abs(attribution).max() or 1.0
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(pixels[n])
        axes[0].set_title(f"True {labels[n]} | pred {classes[k]} ({probs[n, k]:.1%})")
        axes[1].imshow(pixels[n].mean(-1), cmap="gray", alpha=0.5)
        axes[1].imshow(attribution, cmap="bwr", vmin=-limit, vmax=limit, alpha=0.7)
        axes[1].set_title(f"SHAP for predicted class {classes[k]}")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_sample_{n:03d}.png", dpi=120)
        plt.close()
        summary.append({"path": str(test.samples[picks[n]][0].relative_to(ROOT)), "true_class": labels[n],
                        "predicted_class": classes[k], "probability": float(probs[n, k]),
                        "sum_shap_predicted_class": float(attribution.sum()),
                        "mean_abs_shap_by_class": {c: float(np.abs(values[j][n]).mean()) for j, c in enumerate(classes)}})

    (output_dir / "shap_summary.json").write_text(json.dumps(
        {"explainer": "shap.GradientExplainer", "shap_version": shap.__version__, "checkpoint": args.checkpoint,
         "background": args.num_background, "nsamples": args.nsamples, "seed": args.seed, "samples": summary},
        indent=2), encoding="utf8")
    print(f"Wrote {len(summary)} SHAP explanations to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/cnn_best.pth")
    parser.add_argument("--output-dir", default="results/phase3/shap")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--num-background", type=int, default=50)
    parser.add_argument("--nsamples", type=int, default=50, help="Expected-gradients samples per image.")
    parser.add_argument("--seed", type=int, default=42)
    generate_shap(parser.parse_args())
