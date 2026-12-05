"""Calibrate, freeze and evaluate the upload gate on labeled benchmark data.

Protocol
  1. Duplicate-grouped calibration / held-out split from ``splits.json``.
  2. Calibration: run the screen on clean calibration scans and freeze the
     smallest squeeze-L1 threshold whose clean rejection rate is at most
     ``--target-clean-rejection``. The frozen threshold is written to disk
     before any held-out image is scored.
  3. Held-out: compare the same checkpoint and preprocessing with and without
     the gate on the same clean scans, on labeled adversarial fixtures (by
     attack family and budget) and on common image changes (blur, JPEG).

Only measured numbers are written. Settings without verified fixtures are
listed as "Not evaluated".
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from src.eval.adversarial_benchmark import rel
from src.eval.upload_guard import SIGNALS, guard_from_config, jpeg_roundtrip
from src.inference import CLASSES, DEFAULT_CHECKPOINT, Classifier, decode_upload

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/benchmarks/nickparvar_adversarial"
OUT = ROOT / "results/robustness"
THRESHOLD_KEYS = {"logit_squeeze_drift": "logit_drift_threshold", "confidence_margin": "min_confidence_margin",
                  "noise_margin_collapse": "noise_collapse_threshold"}
SWEEP_TARGETS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
CORRUPTIONS = {
    "gaussian_blur_sigma1": lambda im: cv2.GaussianBlur(im, (0, 0), 1.0),
    "jpeg_q50": lambda im: jpeg_roundtrip(im, 50),
    "jpeg_q30": lambda im: jpeg_roundtrip(im, 30),
}
COVERAGE = {  # family -> norms/budgets that a complete threat model would cover
    "FGSM": {"Linf": [1, 2, 4, 8, 16], "L2": ["any"]},
    "PGD": {"Linf": [1, 2, 4, 8, 16], "L2": ["any"]},
    "Square": {"Linf": [2, 4, 8, 16], "L2": ["any"]},
    "Gate-adaptive (attacker optimizes against the screen)": {"Linf": ["any"], "L2": ["any"]},
}


class Recorder:
    """Runs the stage-1 screen with thresholds that never flag and records its raw signals."""

    def __init__(self, classifier, security):
        self.classifier = classifier
        never = {"logit_drift_threshold": float("inf"), "min_confidence_margin": float("-inf"),
                 "noise_collapse_threshold": float("inf")}
        self.guard = guard_from_config({**security, **never}, classifier)
        self.noise = {k: security.get(k) for k in ("noise_sigma", "noise_samples")}

    def __call__(self, image, label):
        start = time.perf_counter()
        inspection = self.guard.inspect(image)
        elapsed = (time.perf_counter() - start) * 1e3
        row = {"label": label, "valid": inspection.image is not None, "gate_ms": elapsed,
               "input_failures": [c.name for c in inspection.checks if c.status == "failed"]}
        if inspection.image is not None:
            row["signals"] = {k: v for k, v in inspection.signals.items() if k in SIGNALS}
        # The classification stage is independent of the screen: score it as the app does.
        fallback = np.asarray(image)
        row["pred"] = CLASSES[int(np.argmax(self.classifier.scores(fallback)))]
        return row


def flags(row, thresholds):
    """Names of signals that exceed their frozen threshold (empty = accepted by the screen)."""
    out = []
    for name, direction in SIGNALS.items():
        value, limit = row["signals"].get(name), thresholds[THRESHOLD_KEYS[name]]
        if value is not None and (value > limit if direction == "high" else value < limit):
            out.append(name)
    return out


def accepted(row, thresholds):
    return row["valid"] and "signals" in row and not flags(row, thresholds)


def clean_metrics(rows, threshold):
    n = len(rows)
    correct = [r.get("pred") == r["label"] for r in rows]
    acc = [accepted(r, threshold) for r in rows]
    n_acc = sum(acc)
    per_class = {}
    for label in CLASSES:
        idx = [i for i, r in enumerate(rows) if r["label"] == label]
        if idx:
            per_class[label] = {
                "samples": len(idx),
                "recall_without_gate": sum(correct[i] for i in idx) / len(idx),
                "acceptance_rate": sum(acc[i] for i in idx) / len(idx),
                "recall_with_gate_abstentions_as_misses": sum(correct[i] and acc[i] for i in idx) / len(idx),
                "recall_among_accepted": (sum(correct[i] and acc[i] for i in idx) / max(sum(acc[i] for i in idx), 1))
                if any(acc[i] for i in idx) else None,
            }
    invalid = sum(not r["valid"] for r in rows)
    return {
        "samples": n,
        "without_gate": {"accuracy": sum(correct) / n},
        "with_gate": {
            "acceptance_rate": n_acc / n, "rejection_rate": 1 - n_acc / n,
            "rejected_invalid_input": invalid / n, "rejected_suspected": (n - n_acc - invalid) / n,
            "accuracy_among_accepted": sum(c and a for c, a in zip(correct, acc)) / n_acc if n_acc else None,
            "all_scans": {"correct_and_accepted": sum(c and a for c, a in zip(correct, acc)) / n,
                          "wrong_and_accepted": sum((not c) and a for c, a in zip(correct, acc)) / n,
                          "abstained": 1 - n_acc / n},
        },
        "per_class": per_class,
    }


def attack_metrics(rows, threshold):
    n = len(rows)
    wrong = [r.get("pred") != r["label"] for r in rows]
    acc = [accepted(r, threshold) for r in rows]
    n_acc, n_success = sum(acc), sum(wrong)
    valid = [r for r in rows if r["valid"] and "signals" in r]
    return {
        "samples": n,
        "attack_success_without_gate": n_success / n,
        "detection_rate": 1 - n_acc / n,
        "detected_invalid_input": sum(not r["valid"] for r in rows) / n,
        "detection_rate_on_successful_attacks": (sum(w and not a for w, a in zip(wrong, acc)) / n_success)
        if n_success else None,
        "residual_misclassification_among_accepted": (sum(w and a for w, a in zip(wrong, acc)) / n_acc)
        if n_acc else None,
        "residual_misclassification_over_all": sum(w and a for w, a in zip(wrong, acc)) / n,
        "flagged_by_signal": {name: (sum(name in flags(r, threshold) for r in valid) / n) for name in SIGNALS},
    }


def calibrate(rows, target):
    """Joint thresholds from clean calibration scans only.

    Each signal gets the same tail quantile q (high tail, or low tail for the
    confidence margin); q is the largest value whose union flags at most
    ``target`` of the input-valid scans. Input-validation rejections are
    reported separately and do not consume this budget.
    """
    valid = [r for r in rows if r["valid"] and "signals" in r]
    names = [n for n in SIGNALS if all(n in r["signals"] for r in valid)]
    sign = np.array([1.0 if SIGNALS[n] == "high" else -1.0 for n in names])
    scores = np.array([[r["signals"][n] for n in names] for r in valid]) * sign

    def limits(q):
        return np.quantile(scores, 1 - q, axis=0, method="higher")

    lo, hi = 0.0, target
    for _ in range(50):
        q = (lo + hi) / 2
        lo, hi = (q, hi) if (scores > limits(q)).any(1).mean() <= target else (lo, q)
    frozen = limits(lo) * sign
    thresholds = {THRESHOLD_KEYS[n]: float(v) for n, v in zip(names, frozen)}
    for n in SIGNALS:  # a signal that was not measured never flags
        thresholds.setdefault(THRESHOLD_KEYS[n], float("inf") if SIGNALS[n] == "high" else float("-inf"))
    flagged = float((scores > limits(lo)).any(1).mean())
    return thresholds, {"clean_calibration_samples": len(rows), "input_invalid": len(rows) - len(valid),
                        "target_clean_flag_rate": target, "calibration_flag_rate": flagged,
                        "per_signal_tail_quantile": lo, "signals": names}


def score_set(recorder, items, transform=None):
    rows = []
    for label, path in items:
        image = decode_upload(Path(path).read_bytes())
        if transform is not None:
            image = transform(image)
        row = recorder(image, label)
        row["path"] = Path(path).as_posix()
        rows.append(row)
    return rows


def evaluate(bench, checkpoint, target, out, limit=None, config=ROOT / "configs/base.yaml"):
    import yaml
    started = time.time()
    splits = json.loads((bench / "splits.json").read_text(encoding="utf8"))
    manifest = json.loads((bench / "manifest.json").read_text(encoding="utf8"))
    security = yaml.safe_load(Path(config).read_text(encoding="utf8")).get("upload_security", {}) \
        if Path(config).is_file() else {}
    out.mkdir(parents=True, exist_ok=True)

    def members(split):
        items = [(g["labels"][0], ROOT / m) for g in splits["splits"] if g["split"] == split
                 and len(g["labels"]) == 1 for m in g["members"]]
        return items[:limit] if limit else items

    classifier = Classifier(checkpoint)
    recorder = Recorder(classifier, security)
    ckpt = {"path": rel(checkpoint), "sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()}

    calibration = score_set(recorder, members("calibration"))
    thresholds, info = calibrate(calibration, target)
    frozen = {"thresholds": thresholds, **info, "noise": recorder.noise, "checkpoint": ckpt,
              "design_selection": "Signals chosen on a calibration-split development attack set "
                                  "(data/benchmarks/nickparvar_dev_calibration); held-out data was not used.",
              "calibration_ids_sha256": hashlib.sha256("\n".join(r["path"] for r in calibration).encode()).hexdigest(),
              "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "frozen_thresholds.json").write_text(json.dumps(frozen, indent=2), encoding="utf8")
    print(f"Frozen thresholds {thresholds} from {len(calibration)} calibration scans")

    held = score_set(recorder, members("held_out"))
    t = time.perf_counter()
    for label, path in members("held_out")[:100]:
        classifier.scores(decode_upload(Path(path).read_bytes()))
    classify_ms = (time.perf_counter() - t) * 1e3 / min(100, len(held))

    sets = {}
    for f in manifest["fixtures"]:
        key = "clean_fixture" if f["kind"] == "clean" else f"{f['attack']}_linf{f['epsilon']}"
        sets.setdefault(key, []).append((f["label"], ROOT / f["path"]))
    fixture_rows = {k: score_set(recorder, v) for k, v in sets.items()}
    attack_rows = {k: v for k, v in fixture_rows.items() if k != "clean_fixture"}
    corruption_rows = {name: score_set(recorder, members("held_out"), fn) for name, fn in CORRUPTIONS.items()}

    tradeoff = []
    for goal in sorted({target, *SWEEP_TARGETS}):
        th, _ = calibrate(calibration, goal)  # thresholds always come from calibration data
        tradeoff.append({"target": goal, "frozen": goal == target,
                         "clean_rejection": clean_metrics(held, th)["with_gate"]["rejection_rate"],
                         "clean_flagged": clean_metrics(held, th)["with_gate"]["rejected_suspected"],
                         **{k: attack_metrics(v, th)["detection_rate"] for k, v in attack_rows.items()}})
    gate_ms = np.array([r["gate_ms"] for r in held])
    evaluated = {(f.get("attack"), f.get("norm"), f.get("epsilon")) for f in manifest["fixtures"] if f["kind"] != "clean"}
    coverage = [{"family": fam, "norm": norm, "budget": b,
                 "status": "Evaluated" if (fam, norm, b) in evaluated else "Not evaluated"}
                for fam, norms in COVERAGE.items() for norm, budgets in norms.items() for b in budgets]
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": ckpt, "preprocessing": f"decode to 8-bit RGB, resize {classifier.image_size}x{classifier.image_size}, ImageNet normalization",
        "benchmark": {"manifest": rel(bench / "manifest.json"),
                      "threat_model": manifest["threat_model"], "generated_utc": manifest["generated_utc"]},
        "split": {k: splits[k] for k in ("images", "groups", "duplicate_groups", "hamming_radius",
                                         "groups_with_training_near_duplicates")},
        "checks_available": {"input_validation": True, "robustness_signals": info["signals"],
                             "cnn_vit_agreement": "Not evaluated (no ViT checkpoint)"},
        "frozen_threshold": frozen,
        "calibration_clean": clean_metrics(calibration, thresholds),
        "held_out_clean": clean_metrics(held, thresholds),
        "clean_fixture_subset": clean_metrics(fixture_rows["clean_fixture"], thresholds) if "clean_fixture" in fixture_rows else None,
        "attacks": {k: {"family": manifest_family(manifest, k), **attack_metrics(v, thresholds)}
                    for k, v in sorted(attack_rows.items())},
        "common_image_changes": {k: {"note": "Benign changes, reported separately from attacks",
                                     **clean_metrics(v, thresholds)} for k, v in corruption_rows.items()},
        "tradeoff_held_out": {"note": "Each row's thresholds are calibrated on the calibration split for that "
                                      "target; the frozen operating point is marked.", "rows": tradeoff},
        "latency_ms": {"gate_mean": float(gate_ms.mean()), "gate_p50": float(np.percentile(gate_ms, 50)),
                       "gate_p95": float(np.percentile(gate_ms, 95)), "classification_only_mean": classify_ms,
                       "device": str(classifier.device), "samples": len(held)},
        "coverage": coverage,
        "runtime_s": round(time.time() - started, 1),
    }
    (out / "gate_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (out / "gate_evaluation.md").write_text(markdown(result), encoding="utf8")
    (out / "per_image_rows.json").write_text(json.dumps({"calibration": calibration, "held_out": held,
                                                         "fixtures": fixture_rows}, indent=0), encoding="utf8")
    return result


def manifest_family(manifest, key):
    attack = key.split("_linf")[0]
    return next((f["family"] for f in manifest["fixtures"] if f.get("attack") == attack), None)


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def markdown(r):
    hc, fz = r["held_out_clean"], r["frozen_threshold"]
    lines = ["# Upload gate evaluation", "", f"Generated {r['generated_utc']} · checkpoint `{r['checkpoint']['path']}` "
             f"(sha256 {r['checkpoint']['sha256'][:12]}) · device {r['latency_ms']['device']}", "",
             "Pipeline: stage 1 robustness screen (pass/block only) -> stage 2 unchanged classification. "
             "Accuracy without the gate is the classifier's own accuracy.", "",
             "Frozen thresholds: " + ", ".join(f"`{k}` {v:.4g}" for k, v in fz["thresholds"].items()) +
             f" (joint target {pct(fz['target_clean_flag_rate'])} of input-valid clean calibration scans flagged; "
             f"{fz['clean_calibration_samples']} calibration scans). {fz['design_selection']}", "",
             "## Clean held-out scans", "", "| Metric | Value |", "|---|---|",
             f"| Samples | {hc['samples']} |", f"| Accuracy without gate | {pct(hc['without_gate']['accuracy'])} |",
             f"| Acceptance / rejection | {pct(hc['with_gate']['acceptance_rate'])} / {pct(hc['with_gate']['rejection_rate'])} |",
             f"| Rejected as invalid input | {pct(hc['with_gate']['rejected_invalid_input'])} |",
             f"| Rejected as suspected | {pct(hc['with_gate']['rejected_suspected'])} |",
             f"| Accuracy among accepted | {pct(hc['with_gate']['accuracy_among_accepted'])} |",
             f"| All scans: correct+accepted / wrong+accepted / abstained | "
             f"{pct(hc['with_gate']['all_scans']['correct_and_accepted'])} / "
             f"{pct(hc['with_gate']['all_scans']['wrong_and_accepted'])} / {pct(hc['with_gate']['all_scans']['abstained'])} |",
             "", "| Class | n | Recall (no gate) | Acceptance | Recall with gate (abstain = miss) |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['samples']} | {pct(v['recall_without_gate'])} | {pct(v['acceptance_rate'])} | "
              f"{pct(v['recall_with_gate_abstentions_as_misses'])} |" for k, v in hc["per_class"].items()]
    lines += ["", "## Adversarial fixtures (held-out sources)", "",
              "| Attack | Family | n | Attack success (no gate) | Detection | Detection on successful | Residual misclass. among accepted | Flagged by drift / margin / noise |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['family']} | {v['samples']} | {pct(v['attack_success_without_gate'])} | {pct(v['detection_rate'])} | "
              f"{pct(v['detection_rate_on_successful_attacks'])} | {pct(v['residual_misclassification_among_accepted'])} | "
              + " / ".join(pct(x) for x in v["flagged_by_signal"].values()) + " |"
              for k, v in r["attacks"].items()]
    lines += ["", "## Common image changes (benign, held-out)", "", "| Change | n | Accuracy (no gate) | Acceptance | Accuracy among accepted |",
              "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['samples']} | {pct(v['without_gate']['accuracy'])} | {pct(v['with_gate']['acceptance_rate'])} | "
              f"{pct(v['with_gate']['accuracy_among_accepted'])} |" for k, v in r["common_image_changes"].items()]
    keys = list(r["attacks"])
    lines += ["", "## Trade-off (held-out)", "", r["tradeoff_held_out"]["note"], "",
              "| Calibration target | Clean rejection (incl. invalid) | Clean flagged | " + " | ".join(keys) + " |",
              "|---" * (len(keys) + 3) + "|"]
    lines += [f"| {pct(row['target'])}{' (frozen)' if row['frozen'] else ''} | {pct(row['clean_rejection'])} | "
              f"{pct(row['clean_flagged'])} | " + " | ".join(pct(row[k]) for k in keys) + " |"
              for row in r["tradeoff_held_out"]["rows"]]
    lat = r["latency_ms"]
    lines += ["", "## Latency", "", f"Gate mean {lat['gate_mean']:.1f} ms (p50 {lat['gate_p50']:.1f}, p95 {lat['gate_p95']:.1f}); "
              f"classification only {lat['classification_only_mean']:.1f} ms; {lat['samples']} scans on {lat['device']}.",
              "", "## Coverage", "", "| Family | Norm | Budget (/255) | Status |", "|---|---|---|---|"]
    lines += [f"| {c['family']} | {c['norm']} | {c['budget']} | {c['status']} |" for c in r["coverage"]]
    lines += ["", f"Checks: {json.dumps(r['checks_available'])}", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, default=BENCH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--target-clean-rejection", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=None, help="Cap images per split (smoke runs only).")
    args = parser.parse_args(argv)
    result = evaluate(args.benchmark, args.checkpoint, args.target_clean_rejection, args.out, args.limit)
    print((args.out / "gate_evaluation.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
