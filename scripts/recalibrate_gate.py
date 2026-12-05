"""Deploy a new CNN checkpoint and recalibrate the upload gate for it.

The gate thresholds and the white-box adversarial fixtures belong to one specific
checkpoint, so replacing ``checkpoints/cnn_best.pth`` requires all of:

1. archive the current checkpoint and gate results;
2. write a slim copy of the candidate (weights + config) as ``checkpoints/cnn_best.pth``;
3. regenerate the calibration-split development attack set and the held-out benchmark
   against the new checkpoint (``src.eval.adversarial_benchmark``);
4. calibrate, freeze and evaluate the gate (``src.eval.evaluate_gate``);
5. write the frozen thresholds and their provenance into ``configs/base.yaml``.

Usage:
    python scripts/recalibrate_gate.py --candidate checkpoints/candidates/cnn_v2.pth --tag cnn_v1
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--tag", required=True, help="Name for the archived previous checkpoint and results")
    parser.add_argument("--target-clean-rejection", type=float, default=0.05)
    args = parser.parse_args()
    from src.eval import adversarial_benchmark, evaluate_gate

    deployed = ROOT / "checkpoints/cnn_best.pth"
    archive = ROOT / "checkpoints/archive"
    archive.mkdir(parents=True, exist_ok=True)
    if deployed.is_file():
        shutil.copy2(deployed, archive / f"{args.tag}.pth")
    robustness = ROOT / "results/robustness"
    old = robustness / f"superseded_{args.tag}"
    old.mkdir(parents=True, exist_ok=True)
    for name in ("frozen_thresholds.json", "gate_evaluation.json", "gate_evaluation.md", "per_image_rows.json"):
        if (robustness / name).is_file():
            shutil.move(str(robustness / name), old / name)

    saved = torch.load(ROOT / args.candidate, map_location="cpu", weights_only=False)
    torch.save({"epoch": saved["epoch"], "model_state_dict": saved["model_state_dict"],
                "best_val_f1": saved.get("best_val_f1"), "config": saved["config"]}, deployed)
    print(f"Deployed {args.candidate} -> {deployed} (sha256 {sha256(deployed)[:12]})", flush=True)

    bench = ROOT / "data/benchmarks"
    adversarial_benchmark.main(["--training", "none", "--out", str(bench / "nickparvar_dev_calibration"),
                                "--attacks", "FGSM:2,8", "PGD:2,8", "Square:8", "--per-class", "15",
                                "--square-per-class", "5", "--fixture-split", "calibration"])
    adversarial_benchmark.main([])
    result = evaluate_gate.evaluate(bench / "nickparvar_adversarial", deployed, args.target_clean_rejection, robustness)

    frozen = result["frozen_threshold"]
    config_path = ROOT / "configs/base.yaml"
    text = config_path.read_text(encoding="utf8")
    for key, value in frozen["thresholds"].items():
        text, n = re.subn(rf"(^\s*{key}:\s*)[-0-9.eE+inf]+", rf"\g<1>{value!r}", text, flags=re.M)
        if n != 1:
            raise RuntimeError(f"Could not update {key} in {config_path}")
    provenance = (f"results/robustness/frozen_thresholds.json (joint {frozen['target_clean_flag_rate']:.0%} clean flag "
                  f"target on {frozen['clean_calibration_samples'] - frozen['input_invalid']} input-valid calibration "
                  f"scans; signals chosen on the calibration-split dev set; cnn_best.pth sha256 "
                  f"{frozen['checkpoint']['sha256'][:12]}; frozen {frozen['frozen_utc']})")
    text, n = re.subn(r'(^\s*threshold_provenance:\s*)".*"', lambda m: f'{m.group(1)}"{provenance}"', text, flags=re.M)
    if n != 1:
        raise RuntimeError("Could not update threshold_provenance")
    config_path.write_text(text, encoding="utf8")
    (robustness / "deployment.json").write_text(json.dumps({
        "deployed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "candidate": str(args.candidate),
        "deployed_sha256": sha256(deployed), "previous_archived_as": f"checkpoints/archive/{args.tag}.pth",
        "thresholds": frozen["thresholds"]}, indent=2), encoding="utf8")
    print("Updated configs/base.yaml thresholds:", frozen["thresholds"])


if __name__ == "__main__":
    main()
