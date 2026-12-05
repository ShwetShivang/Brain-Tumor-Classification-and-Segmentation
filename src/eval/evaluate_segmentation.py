"""Phase 2: evaluate the trained U-Net on the BraTS 2021 validation cases.

Uses the same case-level split and preprocessing as ``src.train.train_unet``
(BraTSSegmentationDataset, split='val'), so no validation case was seen in training.
Dice and IoU are computed on tumor slices; tumor-free brain slices report the share
on which the model predicts any tumor pixel (false-positive slice rate).

Usage:
    python -m src.eval.evaluate_segmentation --checkpoint checkpoints/unet_best.pth
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.eval.common import ROOT, MissingArtifact, base_config, device, require


@torch.no_grad()
def evaluate(args):
    from src.data.segmentation_dataset import BraTSSegmentationDataset
    from src.models.unet import BrainTumorUNet
    dev = device()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = require(args.checkpoint, "U-Net checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = saved.get("config", {})
    model_cfg = cfg.get("model", {})
    model = BrainTumorUNet(encoder_name=model_cfg.get("encoder", "resnet34"), encoder_pretrained=False,
                           in_channels=model_cfg.get("in_channels", 1), out_channels=model_cfg.get("out_channels", 1))
    model.load_state_dict(saved["model_state_dict"])
    model.to(dev).eval()

    ds_cfg = base_config()["datasets"]["brats2021"]
    data_dir = require(ds_cfg.get("raw_dir", "data/raw/brats2021"), "BraTS 2021 dataset")
    data_cfg, train_cfg = cfg.get("data", {}), cfg.get("training", {})
    dataset = BraTSSegmentationDataset(data_dir, split="val", image_size=ds_cfg.get("image_size", 256),
                                       modality=ds_cfg.get("primary_modality", "flair"),
                                       min_tumor_fraction=data_cfg.get("min_tumor_fraction", 0.001),
                                       negative_ratio=data_cfg.get("negative_ratio", 0.3),
                                       val_ratio=train_cfg.get("val_split", 0.2),
                                       seed=cfg.get("project", {}).get("seed", 42))
    if not len(dataset):
        raise MissingArtifact(f"no validation slices found under {data_dir}")
    if args.max_slices:
        dataset.index, dataset.positive = dataset.index[:args.max_slices], dataset.positive[:args.max_slices]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    dices, ious, accs, examples, fp, negatives = [], [], [], [], 0, 0
    for images, masks in loader:
        logits = model(images.to(dev)).float().cpu()
        pred = (logits.sigmoid() > 0.5).float()
        inter = (pred * masks).sum((1, 2, 3))
        total = pred.sum((1, 2, 3)) + masks.sum((1, 2, 3))
        accs += (pred == masks).float().mean((1, 2, 3)).tolist()
        for b in range(len(images)):
            if masks[b].sum() == 0:  # tumor-free slice: only false positives are meaningful
                negatives += 1
                fp += int(pred[b].sum() > 0)
                continue
            dices.append(float(2 * inter[b] / total[b]))
            ious.append(float(inter[b] / (total[b] - inter[b])))
            if len(examples) < args.num_overlays:
                examples.append((images[b, 0].numpy(), masks[b, 0].numpy(), pred[b, 0].numpy(), dices[-1]))

    metrics = {"checkpoint": str(args.checkpoint), "split": "val", "cases": len(dataset.case_dirs),
               "tumor_slices": len(dices), "tumor_free_slices": negatives,
               "false_positive_slice_rate": fp / negatives if negatives else None,
               "mean_dice": float(np.mean(dices)), "median_dice": float(np.median(dices)),
               "mean_iou": float(np.mean(ious)), "mean_pixel_accuracy": float(np.mean(accs)),
               "per_slice_dice": dices}
    (output_dir / "segmentation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")

    if examples:
        fig, axes = plt.subplots(len(examples), 3, figsize=(12, 4 * len(examples)), squeeze=False)
        for row, (img, gt, pr, d) in zip(axes, examples):
            row[0].imshow(img, cmap="gray"); row[0].set_title("FLAIR slice")
            row[1].imshow(gt, cmap="gray"); row[1].set_title("Ground truth")
            row[2].imshow(img, cmap="gray"); row[2].imshow(pr, cmap="Reds", alpha=0.4)
            row[2].contour(gt, colors="lime", linewidths=1); row[2].set_title(f"Prediction (Dice {d:.3f})")
            for ax in row:
                ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / "segmentation_overlays.png")
        plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(dices, bins=20)
    plt.title(f"Dice per validation slice (n={len(dices)})")
    plt.xlabel("Dice")
    plt.ylabel("Slices")
    plt.savefig(output_dir / "dice_distribution.png")
    plt.close()
    print(f"Slices {len(dices)} | mean Dice {metrics['mean_dice']:.4f} | mean IoU {metrics['mean_iou']:.4f} | "
          f"pixel accuracy {metrics['mean_pixel_accuracy']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/unet_best.pth")
    parser.add_argument("--output-dir", default="results/phase2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-overlays", type=int, default=6)
    parser.add_argument("--max-slices", type=int, default=None, help="Cap slices (smoke runs only).")
    evaluate(parser.parse_args())
