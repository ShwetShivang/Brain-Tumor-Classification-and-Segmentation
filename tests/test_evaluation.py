"""Evaluation path on SYNTHETIC labeled fixtures (not benchmark results)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeClassifier, png
from src.inference import CLASSES
import src.eval.evaluate_gate as evaluate_gate
import src.eval.evaluate_robustness as evaluate_robustness

ROOT = Path(__file__).resolve().parents[1]


class PairModel(FakeClassifier):
    def predict(self, images):
        return [int(np.argmax(self.scores(image))) for image in images]


@pytest.fixture
def paired(tmp_path, slice_rgb, perturbed_rgb):
    for split, image in (("clean", slice_rgb), ("perturbed", perturbed_rgb)):
        for label in CLASSES:
            (tmp_path / split / label).mkdir(parents=True)
            (tmp_path / split / label / "s1.png").write_bytes(png(image))
    return tmp_path


def test_paired_evaluator_budget_and_gate(paired):
    model = PairModel(paired / "ckpt")
    with pytest.raises(ValueError, match="Pixel budget exceeded"):
        evaluate_robustness.evaluate(paired / "clean", paired / "perturbed", None, 3, model=model)
    config = paired / "gate.yaml"
    config.write_text("upload_security:\n  logit_drift_threshold: 5.0\n  min_confidence_margin: 1.0\n",
                      encoding="utf8")
    result = evaluate_robustness.evaluate(paired / "clean", paired / "perturbed", None, 4, gate=True,
                                          config=config, model=model)
    assert result["samples"] == 4 and result["changed_pairs"] == 4 and result["pixel_budget"] == 4
    assert result["clean_accuracy"] == 0.25  # the synthetic scorer always predicts glioma
    assert result["gate"]["clean_acceptance"] == 1.0 and result["gate"]["perturbed_detection"] == 1.0


def test_paired_cli_keeps_pixel_budget_flag():
    out = subprocess.run([sys.executable, "-m", "src.eval.evaluate_robustness", "--help"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert "--pixel-budget" in out and "--gate" in out


def sig(drift, margin, collapse=0.0):
    return {"logit_squeeze_drift": drift, "confidence_margin": margin, "noise_margin_collapse": collapse}


def test_joint_calibration_rule():
    rng = np.random.default_rng(0)
    rows = [{"valid": True, "signals": sig(*v)} for v in rng.random((400, 3)) * [10, 20, 2]]
    thresholds, info = evaluate_gate.calibrate(rows, 0.05)
    flagged = [r for r in rows if evaluate_gate.flags(r, thresholds)]
    assert 0.03 <= len(flagged) / len(rows) <= 0.05 == info["target_clean_flag_rate"]
    # Low confidence margin is the suspicious direction; the other two flag high values.
    assert thresholds["min_confidence_margin"] < 2 and thresholds["logit_drift_threshold"] > 9
    # Input-validation rejections are reported separately and do not consume the budget.
    more = rows + [{"valid": False}] * 40
    assert evaluate_gate.calibrate(more, 0.05)[0] == thresholds


def test_gate_metrics_count_abstentions_separately():
    th = {"logit_drift_threshold": 0.5, "min_confidence_margin": -1, "noise_collapse_threshold": 9}
    rows = [{"label": "glioma", "pred": "glioma", "valid": True, "signals": sig(0.0, 5)},
            {"label": "glioma", "pred": "notumor", "valid": True, "signals": sig(0.0, 5)},
            {"label": "glioma", "pred": "glioma", "valid": True, "signals": sig(1.0, 5)},
            {"label": "glioma", "pred": "glioma", "valid": False}]
    m = evaluate_gate.clean_metrics(rows, th)
    assert m["without_gate"]["accuracy"] == 0.75
    assert m["with_gate"]["all_scans"] == {"correct_and_accepted": 0.25, "wrong_and_accepted": 0.25, "abstained": 0.5}
    assert m["with_gate"]["accuracy_among_accepted"] == 0.5
    a = evaluate_gate.attack_metrics(rows, th)
    assert a["detection_rate"] == 0.5 and a["residual_misclassification_among_accepted"] == 0.5
    assert a["flagged_by_signal"]["logit_squeeze_drift"] == 0.25


def test_end_to_end_synthetic_benchmark(tmp_path, monkeypatch, slice_rgb, perturbed_rgb):
    """Labeled synthetic fixtures exercise the full protocol; numbers are not benchmark results."""
    bench = tmp_path / "bench"
    splits, fixtures = [], []
    for i, split in enumerate(["calibration"] * 4 + ["held_out"] * 4):
        path = bench / "src" / "glioma" / f"s{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png(slice_rgb))
        splits.append({"id": i, "labels": ["glioma"], "split": split, "members": [str(path)]})
    for kind, folder, image in (("clean", "clean", slice_rgb), ("adversarial", "pgd_linf4", perturbed_rgb)):
        path = bench / folder / "glioma" / "s4.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png(image))
        fixtures.append({"path": str(path), "kind": kind, "label": "glioma",
                         "attack": None if kind == "clean" else "PGD", "family": "synthetic",
                         "norm": None if kind == "clean" else "Linf", "epsilon": 0 if kind == "clean" else 4})
    (bench / "splits.json").write_text(json.dumps({"images": 8, "groups": 8, "duplicate_groups": 0, "hamming_radius": 4,
                                                   "groups_with_training_near_duplicates": None, "splits": splits}))
    (bench / "manifest.json").write_text(json.dumps({"threat_model": {"label": "SYNTHETIC TEST FIXTURE"},
                                                     "generated_utc": "test", "fixtures": fixtures}))
    ckpt = tmp_path / "cnn.pth"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(evaluate_gate, "Classifier", lambda path: FakeClassifier(path))
    result = evaluate_gate.evaluate(bench, ckpt, 0.05, tmp_path / "out", config=tmp_path / "missing.yaml")
    frozen = json.loads((tmp_path / "out/frozen_thresholds.json").read_text())
    assert frozen["thresholds"] == result["frozen_threshold"]["thresholds"]
    assert result["held_out_clean"]["samples"] == 4
    assert result["attacks"]["PGD_linf4"]["detection_rate"] == 1.0
    assert {c["status"] for c in result["coverage"]} == {"Evaluated", "Not evaluated"}
    assert "Not evaluated" in result["checks_available"]["cnn_vit_agreement"]
    assert (tmp_path / "out/gate_evaluation.md").read_text(encoding="utf8").startswith("# Upload gate evaluation")
