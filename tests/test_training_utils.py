"""Training helpers: ViT layer-wise LR decay, warmup/cosine schedule, config-driven augmentation."""
import numpy as np
import pytest

from src.data.classification_dataset import train_transform
from src.train.classifier_trainer import vit_param_groups, warmup_cosine


def test_vit_layer_decay_gives_head_and_final_norm_full_lr():
    from src.models.vit import BrainTumorViT
    model = BrainTumorViT("vit_tiny_patch16_224", pretrained=False)
    groups = vit_param_groups(model, lr=1.0, weight_decay=0.05, layer_decay=0.5)
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    vit, depth = model.model, len(model.model.blocks)
    assert lr_of[id(vit.head.weight)] == 1.0
    assert lr_of[id(vit.norm.weight)] == 1.0                      # was ~0.5**12 before the fix
    assert lr_of[id(vit.blocks[-1].mlp.fc1.weight)] == 0.5
    assert lr_of[id(vit.patch_embed.proj.weight)] == pytest.approx(0.5 ** (depth + 1))
    decay_of = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert decay_of[id(vit.norm.weight)] == 0.0 and decay_of[id(vit.head.weight)] == 0.05


def test_warmup_then_cosine():
    values = [warmup_cosine(s, 10, 110, 0.01) for s in range(110)]
    assert values[0] == pytest.approx(0.1) and values[9] == pytest.approx(1.0)
    assert values[10] == pytest.approx(1.0) and values[-1] == pytest.approx(0.01, abs=1e-3)
    assert all(a >= b for a, b in zip(values[10:], values[11:]))


def test_train_transform_follows_config():
    image = np.zeros((300, 260, 3), np.uint8)
    image[100:200, 80:180] = 200
    out = train_transform(224, {"horizontal_flip": 0, "rotation_limit": 0, "scale_limit": 0, "translate_limit": 0,
                                "brightness_limit": 0, "contrast_limit": 0})(image=image)["image"]
    assert tuple(out.shape) == (3, 224, 224)
    names = [type(t).__name__ for t in train_transform(224, {"vertical_flip": 0.5, "random_erasing": 0.3}).transforms]
    assert "VerticalFlip" in names and "CoarseDropout" in names
    assert "VerticalFlip" not in [type(t).__name__ for t in train_transform(224).transforms]


def test_segmentation_input_matches_training_preprocessing(monkeypatch):
    """The upload pipeline must feed the U-Net exactly what src.data.figshare_segmentation trained it on."""
    import torch
    from src.data.figshare_segmentation import preprocess
    from src.pipeline import Runtime

    captured = {}

    class Spy(torch.nn.Module):
        def forward(self, x):
            captured["x"] = x.clone()
            return torch.zeros_like(x)

    rng = np.random.default_rng(0)
    gray = np.zeros((300, 280), np.uint8)
    gray[40:260, 30:250] = rng.integers(20, 230, (220, 220))
    rt = Runtime.__new__(Runtime)
    rt.unet = type("U", (), {"available": True, "model": Spy()})()
    rt.classifier = type("C", (), {"device": torch.device("cpu")})()
    mask = rt.segment(np.repeat(gray[..., None], 3, axis=2))
    assert mask.shape == gray.shape and not mask.any()
    expected = preprocess(gray).astype(np.float32) / 255
    assert np.array_equal(captured["x"][0, 0].numpy(), expected)
