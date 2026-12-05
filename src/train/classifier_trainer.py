"""Shared training loop for the Nickparvar 4-class classifiers (CNN and ViT).

Everything comes from the merged config (configs/base.yaml + the model config):

* data: duplicate-grouped train/val split (``group_split``, ``dedup_hamming_radius``);
  training augmentation from ``augmentation.train``.
* optimization: AdamW, linear warmup for ``warmup_epochs`` then cosine decay to
  ``min_learning_rate``, stepped per iteration; gradient clipping; optional AMP on CUDA.
* loss: cross-entropy with optional inverse-frequency class weights and label smoothing;
  optional Mixup (``augmentation.train.mixup_alpha``).
* CNN: backbone frozen for ``model.freeze_backbone_epochs`` epochs.
* ViT: layer-wise learning-rate decay (``training.layer_decay``).
* optional exponential moving average of the weights (``training.ema_decay``); when on,
  validation, checkpoint selection and the saved weights use the EMA model.
* selection: best validation ``training.selection_metric`` (default macro F1), early
  stopping after ``early_stopping_patience`` epochs without improvement.
* final: the best checkpoint is scored on the Testing folder, overall and on the images
  without a Training near-duplicate.
"""
import argparse
import copy
import json
import logging
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard is optional; metrics.json always records the history
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def close(self):
            pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(config_path, base_config_path=ROOT / "configs/base.yaml"):
    import yaml
    config = yaml.safe_load(Path(base_config_path).read_text(encoding="utf8")) or {}
    for key, val in (yaml.safe_load(Path(config_path).read_text(encoding="utf8")) or {}).items():
        if isinstance(val, dict) and isinstance(config.get(key), dict):
            config[key].update(val)
        else:
            config[key] = val
    return config


def vit_param_groups(model, lr, weight_decay, layer_decay):
    """Layer-wise LR decay: embeddings get decay^(L+1), block i gets decay^(L-i), norm/head get 1."""
    vit = model.model
    num_layers = len(vit.blocks)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        local = name.removeprefix("model.")
        if local.startswith(("patch_embed", "cls_token", "pos_embed", "reg_token")):
            layer_id = 0
        elif local.startswith("blocks."):
            layer_id = int(local.split(".")[1]) + 1
        else:  # final norm, fc_norm, head
            layer_id = num_layers + 1
        no_decay = param.ndim == 1 or local.endswith(".bias") or local in ("cls_token", "pos_embed", "reg_token")
        key = (layer_id, no_decay)
        if key not in groups:
            scale = layer_decay ** (num_layers + 1 - layer_id)
            groups[key] = {"params": [], "lr": lr * scale, "lr_scale": scale,
                           "weight_decay": 0.0 if no_decay else weight_decay}
        groups[key]["params"].append(param)
    return list(groups.values())


def plain_param_groups(model, lr, weight_decay):
    decay, no_decay = [], []
    for param in model.parameters():
        (no_decay if param.ndim == 1 else decay).append(param)
    return [{"params": decay, "lr": lr, "lr_scale": 1.0, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "lr_scale": 1.0, "weight_decay": 0.0}]


def warmup_cosine(step, warmup_steps, total_steps, min_ratio):
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    preds, targets, loss = [], [], 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs).float()
        if criterion is not None:
            loss += criterion(outputs, labels).item() * len(labels)
        preds += outputs.argmax(1).cpu().tolist()
        targets += labels.cpu().tolist()
    targets, preds = np.asarray(targets), np.asarray(preds)
    return {"loss": loss / max(len(targets), 1), "accuracy": float(accuracy_score(targets, preds)),
            "macro_f1": float(f1_score(targets, preds, average="macro")),
            "weighted_f1": float(f1_score(targets, preds, average="weighted")),
            "confusion_matrix": confusion_matrix(targets, preds, labels=range(4)).tolist(),
            "targets": targets, "preds": preds}


def build_model(model_type, model_cfg):
    if model_type == "cnn":
        from src.models.cnn import BrainTumorCNN
        return BrainTumorCNN(model_name=model_cfg.get("name", "efficientnet_b0"), num_classes=model_cfg.get("num_classes", 4),
                             pretrained=model_cfg.get("pretrained", True), dropout=model_cfg.get("dropout", 0.3))
    from src.models.vit import BrainTumorViT
    return BrainTumorViT(model_name=model_cfg.get("name", "vit_base_patch16_224"), num_classes=model_cfg.get("num_classes", 4),
                         pretrained=model_cfg.get("pretrained", True), dropout=model_cfg.get("dropout", 0.1))


def train(model_type, args):
    from src.data.classification_dataset import BrainTumorClassificationDataset, evaluation_transform, train_transform
    config = load_config(args.config)
    project, train_cfg, model_cfg = config.get("project", {}), config.get("training", {}), config.get("model", {})
    ds_cfg = config["datasets"]["nickparvar"]
    aug_cfg = config.get("augmentation", {}).get("train", {})
    seed = project.get("seed", 42)
    set_seed(seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() and project.get("device", "auto") in ("auto", "cuda")
                          else "cpu")
    name = args.name or f"{model_type}_best"
    checkpoint_dir = Path(args.checkpoint_dir or ROOT / config["paths"]["checkpoints"])
    results_dir = ROOT / "results" / ("phase1" if model_type == "cnn" else "phase4") / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(results_dir / "runs"))

    size = ds_cfg.get("image_size", 224)
    root = ROOT / ds_cfg.get("raw_dir", "data/raw/nickparvar")
    split = dict(val_ratio=ds_cfg.get("val_split", 0.15), seed=seed, group_split=ds_cfg.get("group_split", True),
                 dedup_radius=ds_cfg.get("dedup_hamming_radius", 2), image_size=size)
    train_ds = BrainTumorClassificationDataset(root, split="train", transform=train_transform(size, aug_cfg), **split)
    val_ds = BrainTumorClassificationDataset(root, split="val", transform=evaluation_transform(size), **split)
    if args.limit:  # smoke runs only
        pick = np.random.default_rng(seed)
        train_ds.samples = [train_ds.samples[i] for i in pick.permutation(len(train_ds.samples))[:args.limit]]
        val_ds.samples = [val_ds.samples[i] for i in pick.permutation(len(val_ds.samples))[:max(args.limit // 4, 8)]]
    logger.info(f"Train {len(train_ds)} | val {len(val_ds)} | train classes {train_ds.get_sample_count_per_class()}")
    workers = args.workers if args.workers is not None else project.get("num_workers", 2)
    batch_size = train_cfg.get("batch_size", 32)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, drop_last=True,
                              pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda", persistent_workers=workers > 0)

    model = build_model(model_type, model_cfg).to(device)
    weights = train_ds.get_class_weights().to(device) if train_cfg.get("class_weights", True) else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=train_cfg.get("label_smoothing", 0.0))
    eval_criterion = nn.CrossEntropyLoss()
    lr, wd = train_cfg.get("learning_rate", 1e-4), train_cfg.get("weight_decay", 1e-4)
    groups = (vit_param_groups(model, lr, wd, train_cfg.get("layer_decay", 0.65)) if model_type == "vit"
              else plain_param_groups(model, lr, wd))
    optimizer = torch.optim.AdamW(groups)
    epochs = args.epochs or train_cfg.get("epochs", 25)
    steps_per_epoch = len(train_loader)
    warmup_steps = train_cfg.get("warmup_epochs", 0) * steps_per_epoch
    min_ratio = train_cfg.get("min_learning_rate", 1e-6) / lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, warmup_steps, epochs * steps_per_epoch, min_ratio))
    use_amp = project.get("mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_decay = train_cfg.get("ema_decay")
    ema = copy.deepcopy(model).eval() if ema_decay else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)
    mixup_alpha = aug_cfg.get("mixup_alpha", train_cfg.get("mixup_alpha", 0.0))
    freeze_epochs = model_cfg.get("freeze_backbone_epochs", 0) if model_type == "cnn" else 0
    metric = train_cfg.get("selection_metric", "macro_f1")
    patience = train_cfg.get("early_stopping_patience", 7)
    clip = train_cfg.get("gradient_clip_max_norm", 1.0)

    start_epoch, best, patience_counter, history = 0, float("-inf"), 0, []
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["train_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ema is not None and "model_state_dict" in ckpt:
            ema.load_state_dict(ckpt["model_state_dict"])
        start_epoch, best = ckpt["epoch"], ckpt.get("best_val_score", best)
        patience_counter, history = ckpt.get("patience_counter", 0), ckpt.get("history", [])
        logger.info(f"Resumed after epoch {start_epoch}")

    def snapshot(epoch, score):
        scored = ema if ema is not None else model
        return {"epoch": epoch, "model_state_dict": scored.state_dict(), "train_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "best_val_score": best, "best_val_f1": score, "selection_metric": metric,
                "patience_counter": patience_counter, "history": history, "config": config}

    for epoch in range(start_epoch, epochs):
        started = time.time()
        if model_type == "cnn":
            model.freeze_backbone() if epoch < freeze_epochs else model.unfreeze_backbone()
        model.train()
        total, n = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if mixup_alpha > 0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                index = torch.randperm(len(inputs), device=device)
                inputs = lam * inputs + (1 - lam) * inputs[index]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels) if mixup_alpha <= 0 else \
                    lam * criterion(outputs, labels) + (1 - lam) * criterion(outputs, labels[index])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                with torch.no_grad():
                    for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
                        e.copy_(e * ema_decay + p.detach() * (1 - ema_decay)) if e.dtype.is_floating_point else e.copy_(p)
            total += loss.item() * len(labels)
            n += len(labels)
        val = evaluate(ema if ema is not None else model, val_loader, device, eval_criterion)
        score = val[metric]
        history.append({"epoch": epoch + 1, "train_loss": total / max(n, 1), "lr": optimizer.param_groups[0]["lr"],
                        **{k: val[k] for k in ("loss", "accuracy", "macro_f1", "weighted_f1")}})
        for key in ("loss", "accuracy", "macro_f1"):
            writer.add_scalar(f"val/{key}", val[key], epoch)
        writer.add_scalar("train/loss", total / max(n, 1), epoch)
        logger.info(f"Epoch {epoch + 1}/{epochs} ({time.time() - started:.0f}s) train loss {total / max(n, 1):.4f} | "
                    f"val loss {val['loss']:.4f} acc {val['accuracy']:.4f} macro F1 {val['macro_f1']:.4f}")
        if score > best:
            best, patience_counter = score, 0
            torch.save(snapshot(epoch + 1, score), checkpoint_dir / f"{name}.pth")
            logger.info(f"  -> new best {metric} {score:.4f}")
        else:
            patience_counter += 1
        torch.save(snapshot(epoch + 1, score), checkpoint_dir / f"{name}_last.pth")
        if patience_counter >= patience:
            logger.info(f"Early stopping after epoch {epoch + 1}")
            break

    # Final: score the selected checkpoint on Testing, overall and without Training near-duplicates.
    best_ckpt = torch.load(checkpoint_dir / f"{name}.pth", map_location=device, weights_only=False)
    final = build_model(model_type, {**model_cfg, "pretrained": False}).to(device)
    final.load_state_dict(best_ckpt["model_state_dict"])
    test_ds = BrainTumorClassificationDataset(root, split="test", transform=evaluation_transform(size), **split)
    test = evaluate(final, DataLoader(test_ds, batch_size=batch_size, num_workers=workers), device)
    dup = test_ds.train_near_duplicate_flags()

    def subset(mask):
        t, p = test["targets"][mask], test["preds"][mask]
        return {"samples": int(mask.sum()), "accuracy": float(accuracy_score(t, p)),
                "macro_f1": float(f1_score(t, p, average="macro")),
                "per_class_recall": {c: float(np.mean(p[t == i] == i)) for c, i in test_ds.class_to_idx.items()
                                     if (t == i).any()}}

    metrics = {"checkpoint": str(checkpoint_dir / f"{name}.pth"), "best_epoch": best_ckpt["epoch"],
               "selection_metric": metric, "best_val_score": best_ckpt["best_val_score"],
               "val_split": "duplicate-grouped" if split["group_split"] else "per-image",
               "test_all": subset(np.ones(len(dup), bool)), "test_without_train_near_duplicates": subset(~dup),
               "history": history}
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    writer.close()
    logger.info(f"Test all {metrics['test_all']['accuracy']:.4f} | without Training near-duplicates "
                f"{metrics['test_without_train_near_duplicates']['accuracy']:.4f} "
                f"(macro F1 {metrics['test_without_train_near_duplicates']['macro_f1']:.4f})")
    return metrics


def main(model_type, default_config):
    parser = argparse.ArgumentParser(description=f"Train the {model_type.upper()} classifier.")
    parser.add_argument("--config", default=str(ROOT / default_config))
    parser.add_argument("--resume", default=None, help="Path to a *_last.pth checkpoint")
    parser.add_argument("--name", default=None, help="Checkpoint stem (default <type>_best)")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Cap training images (smoke runs only).")
    train(model_type, parser.parse_args())
