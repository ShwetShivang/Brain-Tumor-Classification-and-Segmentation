"""Radiology-style report: facts, number check, retry, fallback, measurements, document, PDF and API (no real LLM)."""
import base64
import json
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.report import narrative as nar
from src.report.llm_report import tumor_findings

REPORT = json.loads((Path(__file__).parent / "fixtures/sample_report.json").read_text(encoding="utf8"))


def draft(extra=""):
    facts = nar.facts(REPORT)
    glioma = facts.split("glioma ")[1].split(";")[0]          # e.g. "89.01%"
    return (f"## Findings\nThe AI classification is glioma at {glioma}. {extra}\n\n"
            "## Impression\n- AI classification most consistent with glioma.\n"
            "- Requires review by a qualified radiologist; not a clinical diagnosis.")


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def data_url(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def test_facts_contain_measured_values_and_no_pixels():
    facts = nar.facts(REPORT)
    top = max(REPORT["classification"]["probabilities"].values())
    found = REPORT["explanations"]["segmentation"]["findings"]
    assert nar.pct(top) in facts and REPORT["image"]["identifier"] in facts
    assert "ViT second-opinion" in facts and "Upload gate decision: SCREENING_PASSED" in facts
    assert found["position"] in facts and f"{found['area_percent_of_image']}% of the image" in facts
    assert REPORT["image"]["sha256"] not in facts  # no hash digits to confuse the number check


def test_tumor_findings_measure_the_mask():
    head = np.zeros((400, 400), np.uint8)
    cv2.circle(head, (200, 200), 180, 120, -1)
    mask = np.zeros((400, 400), np.uint8)
    mask[60:100, 280:340] = 1                                   # upper third, image-right
    mask[300:302, 50:52] = 1                                    # a speck below the size floor
    found = tumor_findings(mask, head)
    assert found["detected"] and found["regions"] == 1 and found["area_px"] == 40 * 60  # speck ignored
    assert found["position"] == "upper-right part of the image"
    assert tumor_findings(mask[::-1, ::-1].copy())["position"] == "lower-left part of the image"
    assert found["bounding_box_px"] == {"width": 60, "height": 40}
    assert 2 < found["area_percent_of_head"] < 3
    assert tumor_findings(np.zeros((10, 10), np.uint8)) == {"detected": False}


def test_number_check_accepts_source_values_and_rounding_only():
    source = "- glioma 89.01%; 512 x 512 pixels; Dice 0.8489"
    assert nar.unsupported_numbers("glioma 89.01% (about 89.0%), 512 px, Dice 0.85", source) == []
    assert nar.unsupported_numbers("a 3.2 cm lesion, 89% likely, 1,024 px", source) == ["3.2", "89", "1024"]


def test_verified_draft_is_returned():
    backend = Scripted(draft())
    result = nar.generate(REPORT, {"model": "fake"}, backend)
    assert result.status == "verified" and result.attempts == 1
    assert "SCREENING" not in backend.calls[0][0]["content"]  # facts go in the user turn, not the system prompt
    assert REPORT["image"]["identifier"] in backend.calls[0][1]["content"]


def test_invented_number_triggers_retry_then_passes():
    backend = Scripted(draft("The lesion measures 3.4 cm."), draft())
    result = nar.generate(REPORT, {"model": "fake", "retries": 1}, backend)
    assert result.status == "verified" and result.attempts == 2
    assert "3.4" in backend.calls[1][-1]["content"]  # the retry names the offending number


def test_repeated_failure_falls_back_to_measured_sections():
    backend = Scripted(draft("Volume 12.5 ml."), "## Findings\nOnly one section, 99.9% sure.")
    result = nar.generate(REPORT, {"model": "fake", "retries": 1}, backend)
    assert result.status == "fallback" and len(result.problems) == 2
    assert nar.missing_sections(result.markdown) == [] and "12.5" not in result.markdown
    assert nar.unsupported_numbers(result.markdown, nar.facts(REPORT)) == []  # the template obeys the same check
    assert "radiologist" in nar.section(result.markdown, "Impression")


def test_disabled_and_invalid_reports():
    assert nar.generate(REPORT, {"enabled": False}).status == "disabled"
    with pytest.raises(ValueError):
        nar.generate({"schema": "other"}, {"model": "fake"}, Scripted())


def test_document_has_report_structure():
    result = nar.generate(REPORT, {"model": "fake"}, Scripted(draft()))
    markdown = nar.document(REPORT, result)
    order = ["Study information", "Technique", "Findings", "Quantitative results", "Impression",
             "Recommendation", "Input-quality screening", "Models", "Limitations", "Review"]
    positions = [markdown.index(f"## {name}\n") for name in order]
    assert positions == sorted(positions) and markdown.startswith("# " + nar.TITLE)
    assert "not reviewed by a radiologist" in markdown and "Radiologist review: **pending**" in markdown
    assert "Not recorded (anonymised upload)" in markdown  # never an invented patient


def test_pdf_with_key_images():
    result = nar.generate(REPORT, {"model": "fake"}, Scripted(draft()))
    scan = np.zeros((128, 128, 3), np.uint8)
    cv2.circle(scan, (64, 64), 50, (110, 110, 110), -1)
    mask = np.zeros((128, 128), np.uint8)
    mask[30:50, 70:95] = 1
    from src.report.overlay import tumor_overlay
    figures = nar.key_images({"scan": data_url(scan), "tumor": data_url(tumor_overlay(mask))})
    assert len(figures) == 2 and figures[1][1][40, 80, 0] > figures[0][1][40, 80, 0]  # tumor drawn in red
    assert len(nar.key_images({"scan": scan, "mask": mask})) == 2
    assert nar.key_images({"scan": "not a data url"}) == []
    plain, with_images = nar.to_pdf(REPORT, result), nar.to_pdf(REPORT, result, {"scan": scan, "mask": mask})
    assert plain[:5] == with_images[:5] == b"%PDF-" and len(with_images) > len(plain) > 3000


def test_api_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    import app.api_server as api

    monkeypatch.setattr(nar, "backend_from_config", lambda cfg: (Scripted(draft()), {**nar.DEFAULTS, **(cfg or {})}))
    monkeypatch.setattr(api, "runtime", lambda: type("R", (), {"config": {"report_llm": {"model": "fake"}}})())
    client = TestClient(api.app)
    ok = client.post("/api/narrative", content=json.dumps(REPORT))
    assert ok.status_code == 200 and ok.json()["status"] == "verified"
    assert ok.json()["pdf"].startswith("data:application/pdf;base64,")
    scan = np.full((64, 64, 3), 90, np.uint8)
    wrapped = client.post("/api/narrative", content=json.dumps({"report": REPORT, "images": {"scan": data_url(scan)}}))
    assert wrapped.status_code == 200 and len(wrapped.json()["pdf"]) > len(ok.json()["pdf"])
    assert client.post("/api/narrative", content=b"{}").status_code == 422
    assert client.post("/api/narrative", content=b"not json").status_code == 422


def test_heading_levels_are_normalized():
    text = draft().replace("## Findings", "# Findings").replace("## Impression", "### **Impression**")
    result = nar.generate(REPORT, {"model": "fake"}, Scripted(text))
    assert result.status == "verified" and "## Findings" in result.markdown and "## Impression" in result.markdown
