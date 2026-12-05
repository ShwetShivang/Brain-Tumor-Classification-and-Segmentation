"""Score corresponding clean and perturbed RGB images at one declared pixel budget.

With ``--gate`` the same pairs are also scored through the upload gate (thresholds
from configs/base.yaml), so accuracy with and without the gate is compared on
identical images, checkpoint and preprocessing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.inference import CLASSES, DEFAULT_CHECKPOINT, Classifier, decode_upload


def index(root):
    files = {}
    for label in CLASSES:
        paths = sorted(p for p in (root / label).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not paths:
            raise ValueError(f"Missing images for {label} in {root}")
        for path in paths:
            key = (label, path.stem)
            if key in files:
                raise ValueError(f"Duplicate sample {key} in {root}")
            files[key] = path
    return files


def gate_from_config(model, config_path):
    import yaml
    from src.eval.upload_guard import guard_from_config
    security = yaml.safe_load(Path(config_path).read_text(encoding="utf8")).get("upload_security", {})
    return guard_from_config(security, model)


def evaluate(clean, perturbed, checkpoint, budget, gate=False, config=None, model=None):
    if not 0 <= budget <= 255:
        raise ValueError("Pixel budget must be between 0 and 255.")
    originals, variants = index(clean), index(perturbed)
    if originals.keys() != variants.keys():
        raise ValueError("Clean and perturbed samples must match by class and filename stem.")
    model = model or Classifier(checkpoint)
    guard = gate_from_config(model, config or Path(__file__).resolve().parents[2] / "configs/base.yaml") if gate else None
    counts = np.zeros((len(CLASSES), 4), dtype=int)
    gated = np.zeros(5, dtype=int)  # clean accepted, clean accepted&correct, adv accepted, adv accepted&wrong, adv wrong
    changed = 0
    for key, path in originals.items():
        a, b = [decode_upload(p.read_bytes()) for p in (path, variants[key])]
        if a.shape != b.shape:
            raise ValueError(f"Image dimensions differ for {key}")
        distance = int(np.abs(a.astype(np.int16) - b).max())
        if distance > budget:
            raise ValueError(f"Pixel budget exceeded for {key}: {distance}")
        changed += int(distance > 0)
        y = CLASSES.index(key[0])
        first, second = model.predict([a, b])
        counts[y] += [1, first == y, second == y, first == second == y]
        if guard is not None:
            ok_a, ok_b = guard.inspect(a).passed, guard.inspect(b).passed
            gated += [ok_a, ok_a and first == y, ok_b, ok_b and second != y, second != y]
    n, clean_hits, perturbed_hits, both = counts.sum(axis=0)
    result = dict(checkpoint=str(checkpoint), pixel_budget=budget, samples=int(n), changed_pairs=changed,
                clean_accuracy=clean_hits/n, perturbed_accuracy=perturbed_hits/n,
                paired_robust_accuracy=both/n,
                per_class={label: dict(samples=int(row[0]), clean_recall=row[1]/row[0],
                                       perturbed_recall=row[2]/row[0]) for label, row in zip(CLASSES, counts)})
    if guard is not None:
        result["gate"] = dict(
            thresholds=guard.thresholds, clean_acceptance=gated[0]/n,
            clean_accuracy_among_accepted=gated[1]/gated[0] if gated[0] else None,
            clean_correct_and_accepted=gated[1]/n, perturbed_detection=1 - gated[2]/n,
            perturbed_residual_misclassification_among_accepted=gated[3]/gated[2] if gated[2] else None,
            perturbed_wrong_without_gate=gated[4]/n)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--perturbed", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--pixel-budget", type=int, required=True)
    parser.add_argument("--gate", action="store_true", help="Also score both images through the upload gate.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/base.yaml")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.clean, args.perturbed, args.checkpoint, args.pixel_budget, args.gate, args.config),
                     indent=2, default=float))
