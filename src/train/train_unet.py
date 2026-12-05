"""
Phase 2: Train the U-Net segmentation model on BraTS 2021 FLAIR slices.

Data: cached 2D slices (src.data.segmentation_dataset), split by case with
``training.val_split`` of the cases held out. Tumor slices and tumor-free brain
slices are both used, so validation reports Dice on tumor slices and the false-
positive rate on tumor-free slices.

Usage:
    python -m src.train.train_unet --config configs/unet_segmentation.yaml
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.train.classifier_trainer import ROOT, load_config, set_seed, warmup_cosine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def dice_loss(logits, target, smooth=1.0):
    prob = torch.sigmoid(logits.float())
    inter = (prob * target).sum((1, 2, 3))
    total = prob.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return 1 - ((2 * inter + smooth) / (total + smooth)).mean()


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5, min_pixels=0):
    """Dice/IoU on tumor slices; false-positive slice rate on tumor-free slices."""
    model.eval()
    dice, iou, fp_slices, neg = [], [], 0, 0
    for images, masks in loader:
        pred = (torch.sigmoid(model(images.to(device)).float()) > threshold).float().cpu()
        area = pred.sum((1, 2, 3))
        pred[area <= min_pixels] = 0
        truth = masks.sum((1, 2, 3)) > 0
        inter = (pred * masks).sum((1, 2, 3))
        total = pred.sum((1, 2, 3)) + masks.sum((1, 2, 3))
        for i in range(len(images)):
            if truth[i]:
                dice.append(float(2 * inter[i] / total[i]))
                iou.append(float(inter[i] / (total[i] - inter[i])))
            else:
                neg += 1
                fp_slices += int(pred[i].sum() > 0)
    return {"dice": float(np.mean(dice)) if dice else 0.0, "iou": float(np.mean(iou)) if iou else 0.0,
            "tumor_slices": len(dice), "tumor_free_slices": neg,
            "false_positive_slice_rate": fp_slices / neg if neg else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs/unet_segmentation.yaml"))
    parser.add_argument("--name", default="unet_best")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    from src.data.segmentation_dataset import BraTSSegmentationDataset
    from src.models.unet import BrainTumorUNet
    config = load_config(args.config)
    project, model_cfg, train_cfg = config.get("project", {}), config.get("model", {}), config.get("training", {})
    data_cfg, ds_cfg = config.get("data", {}), config["datasets"]["brats2021"]
    seed = project.get("seed", 42)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir = Path(args.checkpoint_dir or ROOT / config["paths"]["checkpoints"])
    results_dir = ROOT / "results/phase2" / args.name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    common = dict(image_size=ds_cfg.get("image_size", 256), modality=ds_cfg.get("primary_modality", "flair"),
                  min_tumor_fraction=data_cfg.get("min_tumor_fraction", 0.001),
                  negative_ratio=data_cfg.get("negative_ratio", 0.3),
                  val_ratio=train_cfg.get("val_split", ds_cfg.get("val_split", 0.2)), seed=seed)
    if data_cfg.get("source", "brats") == "figshare":
        # Upload-domain data: Figshare T1-CE slices with tumor masks (patient split) + Nickparvar no-tumor slices.
        from src.data.figshare_segmentation import FigshareSegmentationDataset
        train_ds, val_ds = FigshareSegmentationDataset("train", seed=seed), FigshareSegmentationDataset("val", seed=seed)
        logger.info(f"Figshare+Nickparvar: train {len(train_ds)} slices ({int(train_ds.positive.sum())} tumor) | "
                    f"val {len(val_ds)} slices ({int(val_ds.positive.sum())} tumor)")
    else:
        root = ROOT / ds_cfg.get("raw_dir", "data/raw/brats2021")
        train_ds = BraTSSegmentationDataset(root, split="train", **common)
        val_ds = BraTSSegmentationDataset(root, split="val", **common)
        logger.info(f"Train {len(train_ds.case_dirs)} cases / {len(train_ds)} slices "
                    f"({int(train_ds.positive.sum())} tumor) | val {len(val_ds.case_dirs)} cases / {len(val_ds)} slices")
    workers = args.workers if args.workers is not None else project.get("num_workers", 2)
    batch = train_cfg.get("batch_size", 16)
    per_epoch = min(train_cfg.get("samples_per_epoch", len(train_ds)), len(train_ds))
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=False, num_samples=per_epoch)
    train_loader = DataLoader(train_ds, batch_size=batch, sampler=sampler, num_workers=workers, drop_last=True,
                              pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch * 2, num_workers=workers, persistent_workers=workers > 0)

    model = BrainTumorUNet(encoder_name=model_cfg.get("encoder", "resnet34"),
                           encoder_pretrained=model_cfg.get("encoder_pretrained", True),
                           in_channels=model_cfg.get("in_channels", 1), out_channels=model_cfg.get("out_channels", 1)).to(device)
    init = train_cfg.get("init_checkpoint")
    if init and (ROOT / init).is_file():  # e.g. start from the BraTS U-Net and adapt it to the upload domain
        model.load_state_dict(torch.load(ROOT / init, map_location=device, weights_only=False)["model_state_dict"])
        logger.info(f"Initialized from {init}")
    bce = nn.BCEWithLogitsLoss()
    w_bce, w_dice = train_cfg.get("bce_weight", 0.5), train_cfg.get("dice_weight", 0.5)
    lr = train_cfg.get("learning_rate", 3e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=train_cfg.get("weight_decay", 1e-4))
    epochs = args.epochs or train_cfg.get("epochs", 30)
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup_cosine(
        s, train_cfg.get("warmup_epochs", 1) * steps, epochs * steps, train_cfg.get("min_learning_rate", 1e-6) / lr))
    use_amp = project.get("mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    patience, best, wait, history = train_cfg.get("early_stopping_patience", 8), -1.0, 0, []

    for epoch in range(epochs):
        started, total = time.time(), 0.0
        model.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
            loss = w_bce * bce(logits.float(), masks) + w_dice * dice_loss(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.get("gradient_clip_max_norm", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        val = evaluate(model, val_loader, device)
        # Selection rewards overlap on tumor slices and penalizes predictions on tumor-free ones.
        score = val["dice"] - 0.5 * (val["false_positive_slice_rate"] or 0)
        history.append({"epoch": epoch + 1, "train_loss": total / max(steps, 1), **val, "score": score})
        logger.info(f"Epoch {epoch + 1}/{epochs} ({time.time() - started:.0f}s) loss {total / max(steps, 1):.4f} | "
                    f"Dice {val['dice']:.4f} IoU {val['iou']:.4f} FP-slice {val['false_positive_slice_rate']:.3f}")
        if score > best:
            best, wait = score, 0
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "best_val_dice": val["dice"],
                        "val": val, "config": config}, checkpoint_dir / f"{args.name}.pth")
            logger.info(f"  -> new best (score {score:.4f})")
        else:
            wait += 1
            if wait >= patience:
                logger.info(f"Early stopping after epoch {epoch + 1}")
                break

    best_ckpt = torch.load(checkpoint_dir / f"{args.name}.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final = evaluate(model, val_loader, device)
    (results_dir / "metrics.json").write_text(json.dumps(
        {"checkpoint": str(checkpoint_dir / f"{args.name}.pth"), "best_epoch": best_ckpt["epoch"],
         "validation": final, "val_cases": len(getattr(val_ds, "case_dirs", [])) or None, "history": history}, indent=2), encoding="utf8")
    logger.info(f"Best epoch {best_ckpt['epoch']}: Dice {final['dice']:.4f}, IoU {final['iou']:.4f}, "
                f"false-positive slice rate {final['false_positive_slice_rate']:.3f}")


if __name__ == "__main__":
    main()
