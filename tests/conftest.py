"""Shared fixtures: a deterministic fake CNN and a runtime with spied downstream stages."""
from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import Component, Runtime  # noqa: E402


def make_slice():
    y, x = np.ogrid[:160, :160]
    gray = np.zeros((160, 160), np.uint8)
    gray[((x - 80) / 44) ** 2 + ((y - 80) / 56) ** 2 < 1] = 170
    return np.repeat(gray[:, :, None], 3, axis=2)


def scores(image):
    # Class 1 wins only when the centre red intensity rises above ~172. A +4
    # change at one pixel (a bounded sign-gradient fixture) flips the class,
    # and squeezing that pixel back flips it again.
    value = (float(np.asarray(image)[80, 80, 0]) - 172) * 4
    return torch.tensor([0., value, -20., -20.]).softmax(0).tolist()


def png(image):
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def slice_rgb():
    return make_slice()


@pytest.fixture
def perturbed_rgb():
    changed = make_slice()
    changed[80, 80, 0] += 4
    return changed


class FakeClassifier:
    image_size = 224
    architecture = "fake_cnn"
    device = torch.device("cpu")

    def __init__(self, checkpoint, fail=False):
        self.checkpoint = checkpoint
        self.metadata = {"epoch": 1, "best_val_f1": 0.5}
        self.fail = fail

    def scores(self, image):
        if self.fail:
            raise RuntimeError("CUDA out of memory (simulated)")
        return scores(image)

    def scores_batch(self, images):
        return [self.scores(image) for image in images]


@pytest.fixture
def make_runtime(tmp_path):
    def build(cnn=True, fail=False, config=None):
        ckpt = tmp_path / "cnn_best.pth"
        if cnn:
            ckpt.write_bytes(b"fake checkpoint")
        else:
            ckpt.unlink(missing_ok=True)
        cfg = tmp_path / "base.yaml"
        cfg.write_text(config or "upload_security:\n  logit_drift_threshold: 5.0\n  min_confidence_margin: 1.0\n"
                       "  model_disagreement_threshold: 0.35\n  threshold_provenance: test\n", encoding="utf8")
        runtime = Runtime(checkpoints=tmp_path, config_path=cfg, fixture_manifest=tmp_path / "none.json",
                          classifier=FakeClassifier(ckpt, fail) if cnn else None,
                          vit=Component("vit", tmp_path / "vit_best.pth", reason="Checkpoint not found: vit_best.pth"),
                          unet=Component("unet", tmp_path / "unet_best.pth", reason="Checkpoint not found: unet_best.pth"))
        runtime.grad_cam = Mock(return_value=np.full((160, 160), 0.5))
        runtime.segment = Mock(return_value=None)
        runtime.patch_attention = Mock(return_value=None)
        return runtime
    return build
