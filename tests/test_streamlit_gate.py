"""The Streamlit fallback enforces the gate and clears stale outputs on a new image."""
from pathlib import Path

import pytest

from conftest import png
import app.demo_samples
import src.pipeline as pipeline

APP = str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py")


@pytest.fixture
def streamlit_app(monkeypatch, tmp_path, make_runtime, slice_rgb, perturbed_rgb):
    from streamlit.testing.v1 import AppTest
    folder = tmp_path / "glioma"
    folder.mkdir()
    (folder / "a_clean.png").write_bytes(png(slice_rgb))
    (folder / "b_perturbed.png").write_bytes(png(perturbed_rgb))
    runtime = make_runtime()
    monkeypatch.setattr(pipeline, "get_runtime", lambda: runtime)
    monkeypatch.setattr(app.demo_samples, "sample_paths", lambda directory: sorted(folder.glob("*.png")))
    return AppTest.from_file(APP).run(timeout=60), runtime


def test_accept_then_block_clears_outputs(streamlit_app):
    at, runtime = streamlit_app
    assert not at.exception
    assert at.selectbox[0].value == "glioma/a_clean.png"
    assert at.metric and len(at.get("download_button")) == 2
    assert runtime.grad_cam.call_count == 1
    at.selectbox[0].select("glioma/b_perturbed.png").run(timeout=60)
    assert not at.exception
    assert at.error[0].value == "Adversarial perturbation suspected"
    assert not at.metric and not at.get("download_button")
    assert runtime.grad_cam.call_count == 1  # no Grad-CAM for the blocked scan
    for label, failure in (("Color tint", "channel_consistency"), ("Bright border", "dark_border"),
                           ("Removed contrast", "grayscale_contrast")):
        at.selectbox[0].select(f"Rejection demo / {label}").run(timeout=60)
        assert not at.exception and at.error[0].value == "Invalid input"
        assert failure in at.dataframe[0].value["Check"].tolist()
        assert not at.metric and not at.get("download_button")
    assert runtime.segment.call_count == 1
    at.selectbox[0].select("glioma/a_clean.png").run(timeout=60)
    assert at.metric and runtime.grad_cam.call_count == 2
