"""Gate outcomes, downstream isolation and API contract."""
import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest

from conftest import png, scores
from src.eval.upload_guard import (ADVERSARIAL_SUSPECTED, INVALID_INPUT, SCREENING_PASSED,
                                   SCREENING_UNAVAILABLE, MRIUploadGuard)
import src.pipeline as pipeline
import src.report.llm_report as llm_report


# --- guard -------------------------------------------------------------

def test_invalid_inputs_run_no_model(slice_rgb):
    scorer = Mock(side_effect=AssertionError("Classifier ran on invalid input"))
    guard = MRIUploadGuard(scorer)
    colorful = slice_rgb.copy()
    colorful[..., 1] = 255
    cases = {"channel_consistency": colorful, "grayscale_contrast": np.zeros_like(slice_rgb),
             "min_dimension": slice_rgb[:120], "dark_border": 255 - slice_rgb, "decode": b"broken"}
    for failed, image in cases.items():
        decision = guard.inspect(image)
        assert decision.status == INVALID_INPUT
        assert failed in [c.name for c in decision.checks if c.status == "failed"]
        assert decision.failures
    scorer.assert_not_called()


def test_clean_passes_and_lists_checks(slice_rgb):
    decision = MRIUploadGuard(scores, logit_drift_threshold=5).inspect(slice_rgb)
    assert decision.status == SCREENING_PASSED
    names = {c.name: c.status for c in decision.checks}
    assert names["logit_squeeze_drift"] == names["confidence_margin"] == "passed"
    assert names["noise_margin_collapse"] == "unavailable"
    assert names["cnn_vit_agreement"] == "unavailable"
    assert decision.scores.argmax() == 0


def test_model_disagreement_flags(slice_rgb):
    decision = MRIUploadGuard(scores, lambda image: [0., 1., 0., 0.]).inspect(slice_rgb)
    assert decision.status == ADVERSARIAL_SUSPECTED
    assert decision.top1_disagreement and decision.consensus_l1 > 0.35


def test_bounded_sign_fixture_is_suspected(slice_rgb, perturbed_rgb):
    assert np.abs(perturbed_rgb.astype(int) - slice_rgb).max() == 4
    decision = MRIUploadGuard(scores, logit_drift_threshold=5).inspect(perturbed_rgb)
    assert decision.status == ADVERSARIAL_SUSPECTED and decision.signals["logit_squeeze_drift"] > 5
    assert any("logit change" in f for f in decision.failures)


def test_unavailable_outcomes(slice_rgb):
    assert MRIUploadGuard(None, unavailable_reason="Checkpoint not found").inspect(slice_rgb).status \
        == SCREENING_UNAVAILABLE
    broken = Mock(side_effect=RuntimeError("device lost"))
    decision = MRIUploadGuard(broken).inspect(slice_rgb)
    assert decision.status == SCREENING_UNAVAILABLE and "device lost" in decision.failures[0]
    required = MRIUploadGuard(scores, require_model_agreement=True).inspect(slice_rgb)
    assert required.status == SCREENING_UNAVAILABLE and "Model agreement is required" in required.failures[0]
    # Invalid input is still reported precisely when the model is missing.
    assert MRIUploadGuard(None).inspect(slice_rgb[:100]).status == INVALID_INPUT


# --- pipeline ----------------------------------------------------------

@pytest.fixture
def report_spy(monkeypatch):
    spy = Mock(wraps=llm_report.build_report)
    monkeypatch.setattr(llm_report, "build_report", spy)
    return spy


def assert_nothing_downstream(runtime, report_spy):
    runtime.grad_cam.assert_not_called()
    runtime.segment.assert_not_called()
    runtime.patch_attention.assert_not_called()
    report_spy.assert_not_called()


def test_passed_releases_outputs(make_runtime, slice_rgb, report_spy):
    runtime = make_runtime()
    analysis = pipeline.analyze(png(slice_rgb), runtime=runtime)
    assert analysis.released and analysis.http_status == 200
    runtime.grad_cam.assert_called_once()
    report = analysis.report
    assert report["gate"]["decision"] == SCREENING_PASSED
    assert set(report["classification"]["probabilities"]) == {"glioma", "meningioma", "notumor", "pituitary"}
    assert report["image"]["sha256"] == hashlib.sha256(png(slice_rgb)).hexdigest()
    assert report["models"]["vit"]["available"] is False and report["models"]["unet"]["available"] is False
    assert report["explanations"]["segmentation"]["dice"] is None
    assert "omitted" in report["image"]["original_filename"]
    text = llm_report.render_text(report)
    for section in ("UPLOAD GATE", "logit_squeeze_drift", "Grad-CAM", "Dice / IoU: not computed", "LIMITATIONS"):
        assert section in text
    json.dumps(report)


@pytest.mark.parametrize("case,decision,status", [
    ("invalid", INVALID_INPUT, 422), ("suspected", ADVERSARIAL_SUSPECTED, 409),
    ("missing", SCREENING_UNAVAILABLE, 503), ("runtime", SCREENING_UNAVAILABLE, 503)])
def test_blocked_never_runs_downstream(make_runtime, slice_rgb, perturbed_rgb, report_spy, case, decision, status):
    runtime = make_runtime(cnn=case != "missing", fail=case == "runtime")
    data = png({"invalid": np.zeros_like(slice_rgb), "suspected": perturbed_rgb}.get(case, slice_rgb))
    analysis = pipeline.analyze(data, runtime=runtime)
    assert analysis.gate["decision"] == decision and analysis.http_status == status
    assert analysis.report is None and analysis.heatmap is None and analysis.scores is None
    assert analysis.gate["message"]
    assert_nothing_downstream(runtime, report_spy)


def test_known_fixture_label_is_reserved_for_manifest(make_runtime, slice_rgb, report_spy):
    runtime = make_runtime()
    data = png(slice_rgb)
    runtime.fixtures = {hashlib.sha256(data).hexdigest(): {
        "kind": "adversarial", "attack": "PGD", "epsilon": 4, "target_checkpoint": "checkpoints/cnn_best.pth"}}
    analysis = pipeline.analyze(data, runtime=runtime)
    assert analysis.gate["decision"] == pipeline.KNOWN_ADVERSARIAL
    assert analysis.gate["title"] == "Known adversarial test image"
    assert analysis.gate["screen_decision"] == SCREENING_PASSED  # reported honestly
    assert_nothing_downstream(runtime, report_spy)
    # Without a manifest entry the same pixels are never labeled as a known attack.
    runtime.fixtures = {}
    assert pipeline.analyze(data, runtime=runtime).gate["decision"] == SCREENING_PASSED


# --- API ---------------------------------------------------------------

@pytest.fixture
def client(monkeypatch, make_runtime):
    from fastapi.testclient import TestClient
    import app.api_server as api
    holder = {"runtime": make_runtime()}
    monkeypatch.setattr(api, "runtime", lambda: holder["runtime"])
    return TestClient(api.app), holder


def test_api_outcomes(client, slice_rgb, perturbed_rgb, report_spy, make_runtime):
    http, holder = client
    ok = http.post("/api/predict?name=patient_jane.png", content=png(slice_rgb))
    assert ok.status_code == 200
    body = ok.json()
    assert body["gate"]["decision"] == SCREENING_PASSED and body["overlay"].startswith("data:image/png")
    assert "patient_jane" not in json.dumps(body["report"]) and "patient_jane" not in body["text"]
    report_spy.reset_mock()
    for stage in ("grad_cam", "segment", "patch_attention"):
        getattr(holder["runtime"], stage).reset_mock()
    for data, code, decision in ((np.zeros_like(slice_rgb), 422, INVALID_INPUT),
                                 (perturbed_rgb, 409, ADVERSARIAL_SUSPECTED)):
        response = http.post("/api/predict", content=png(data))
        detail = response.json()["detail"]
        assert response.status_code == code and detail["outcome"] == decision
        assert detail["gate"]["checks"] and "report" not in detail and "overlay" not in detail
        preview = http.post("/api/robustness-preview?pixel_budget=2", content=png(data))
        assert preview.status_code == code
    assert_nothing_downstream(holder["runtime"], report_spy)
    holder["runtime"] = make_runtime(cnn=False)
    missing = http.post("/api/predict", content=png(slice_rgb))
    assert missing.status_code == 503 and "Checkpoint not found" in missing.json()["detail"]["message"]
    status = http.get("/api/status").json()
    assert status["cnn"] is False and status["components"]["vit"]["reason"]


def test_report_cli_refuses_blocked(monkeypatch, tmp_path, make_runtime, perturbed_rgb):
    runtime = make_runtime()
    monkeypatch.setattr(pipeline, "get_runtime", lambda: runtime)
    image = tmp_path / "x.png"
    image.write_bytes(png(perturbed_rgb))
    monkeypatch.setattr("sys.argv", ["llm_report", "--image-path", str(image), "--output-dir", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as exit_info:
        llm_report.main()
    assert exit_info.value.code == 2 and not (tmp_path / "out").exists()


def test_corrupt_checkpoint_is_unavailable_not_a_crash(tmp_path, slice_rgb):
    (tmp_path / "cnn_best.pth").write_bytes(b"not a checkpoint")
    cfg = tmp_path / "base.yaml"
    cfg.write_text("upload_security: {}\n", encoding="utf8")
    runtime = pipeline.Runtime(checkpoints=tmp_path, config_path=cfg, fixture_manifest=tmp_path / "none.json")
    analysis = pipeline.analyze(png(slice_rgb), runtime=runtime)
    assert analysis.gate["decision"] == SCREENING_UNAVAILABLE
    assert "failed to load" in analysis.gate["message"]


def test_classification_stage_is_independent_of_screen(make_runtime, slice_rgb, monkeypatch):
    """Stage 2 runs its own CNN pass on the original image; screen values never feed it."""
    runtime = make_runtime()
    real_inspect = runtime.guard.inspect

    def tampered(data):
        inspection = real_inspect(data)
        inspection.scores = np.array([0., 0., 0., 1.])  # would claim "pituitary" if reused
        return inspection
    monkeypatch.setattr(runtime.guard, "inspect", tampered)
    analysis = pipeline.analyze(png(slice_rgb), runtime=runtime)
    assert analysis.released
    assert analysis.report["classification"]["predicted_class"] == "glioma"
    assert analysis.scores == pytest.approx(dict(zip(("glioma", "meningioma", "notumor", "pituitary"),
                                                     scores(slice_rgb))))
