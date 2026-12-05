"""How well each overlay marks the tumor, measured against hand-drawn masks.

Test data: Figshare test patients (patient-level split, never used for training or
model selection) with tumor masks, plus Nickparvar Testing no-tumor slices. Images go
through the same code as uploads (``src.pipeline.Runtime``).

* U-Net: Dice / IoU per tumor class; share of healthy slices with any predicted pixel.
* Grad-CAM (CNN, at each layer in ``LAYERS``): pointing game (the hottest pixel lies
  inside the mask), share of heat inside the mask, and Dice of the top-heat region
  (area matched to the true mask) - a direct comparison with the U-Net.
* Baseline: pointing at the image center, to show what chance-level localization is.

Usage:
    python -m src.eval.evaluate_localization --unet checkpoints/unet_best.pth
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.figshare_segmentation import CACHE, LABELS, ROOT, prepare_cache
from src.inference import CLASSES

LAYERS = {"conv_head (7x7, pre-activation)": lambda m: m.model.conv_head,
          "bn2 (7x7, post-activation)": lambda m: m.model.bn2,
          "blocks[5] (7x7)": lambda m: m.model.blocks[5],
          "blocks[4] (14x14)": lambda m: m.model.blocks[4]}
NAMES = {v: k for k, v in LABELS.items()}


def grad_cam(classifier, image, label, layer):
    from captum.attr import LayerAttribution, LayerGradCam
    x = classifier.transform(image=image)["image"].unsqueeze(0).to(classifier.device)
    with torch.enable_grad():
        attr = LayerGradCam(classifier.model, layer).attribute(x.requires_grad_(), label, relu_attributions=True)
    heat = LayerAttribution.interpolate(attr, image.shape[:2], interpolate_mode="bilinear")[0, 0].detach().cpu().numpy()
    return heat if np.isfinite(heat).all() and heat.max() > 0 else None


def dice(a, b):
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unet", type=Path, default=ROOT / "checkpoints/unet_best.pth")
    parser.add_argument("--out", type=Path, default=ROOT / "results/localization")
    args = parser.parse_args()
    from src.pipeline import Runtime, _load_optional
    from src.models.unet import BrainTumorUNet
    prepare_cache()
    runtime = Runtime()
    if args.unet.resolve() != (ROOT / "checkpoints/unet_best.pth").resolve():
        runtime.unet = _load_optional("unet", args.unet, lambda cfg: BrainTumorUNet(encoder_name=cfg["encoder"],
                                      encoder_pretrained=False), runtime.classifier.device)
    labels = np.load(CACHE / "test_labels.npy")
    paths = (CACHE / "test_paths.txt").read_text(encoding="utf8").splitlines()
    seg, cam = {}, {name: {"hit": [], "inside": [], "dice": []} for name in LAYERS}
    center_hits, healthy_fp, healthy_area = [], [], []
    for path, label in zip(paths, labels):
        gray = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
        image = np.repeat(gray[..., None], 3, axis=2)
        mask = runtime.segment(image).astype(bool)
        if label == 0:
            healthy_fp.append(bool(mask.any()))
            healthy_area.append(float(mask.mean()))
            continue
        p = Path(path)
        truth = cv2.imread(str(ROOT / p.parent.parent / "masks" / p.name), cv2.IMREAD_GRAYSCALE) > 127
        cls = NAMES[int(label)]
        seg.setdefault(cls, []).append((dice(mask, truth), float((mask & truth).sum() / max((mask | truth).sum(), 1))))
        h, w = truth.shape
        center_hits.append(bool(truth[h // 2, w // 2]))
        target = CLASSES.index(cls)
        for name, get in LAYERS.items():
            heat = grad_cam(runtime.classifier, image, target, get(runtime.classifier.model))
            if heat is None:
                cam[name]["hit"].append(False); cam[name]["inside"].append(0.0); cam[name]["dice"].append(0.0)
                continue
            y, x = np.unravel_index(np.argmax(heat), heat.shape)
            cam[name]["hit"].append(bool(truth[y, x]))
            cam[name]["inside"].append(float(heat[truth].sum() / heat.sum()))
            top = heat >= np.quantile(heat, 1 - truth.mean())  # same area as the true tumor
            cam[name]["dice"].append(dice(top, truth))

    all_seg = [d for v in seg.values() for d in v]
    result = {
        "test_set": {"tumor_slices": len(all_seg), "healthy_slices": len(healthy_fp),
                     "source": "Figshare test patients (patient split) + Nickparvar Testing/notumor"},
        "unet": {"checkpoint": str(args.unet.relative_to(ROOT) if args.unet.is_absolute() else args.unet),
                 "mean_dice": float(np.mean([d for d, _ in all_seg])), "median_dice": float(np.median([d for d, _ in all_seg])),
                 "mean_iou": float(np.mean([i for _, i in all_seg])),
                 "per_class_dice": {c: float(np.mean([d for d, _ in v])) for c, v in sorted(seg.items())},
                 "detected_share": float(np.mean([d > 0 for d, _ in all_seg])),
                 "healthy_slices_with_any_mark": float(np.mean(healthy_fp)),
                 "healthy_mean_marked_area": float(np.mean(healthy_area))},
        "grad_cam": {name: {"pointing_game": float(np.mean(v["hit"])), "heat_inside_mask": float(np.mean(v["inside"])),
                            "top_area_dice": float(np.mean(v["dice"]))} for name, v in cam.items()},
        "center_point_baseline": float(np.mean(center_hits)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "localization.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
