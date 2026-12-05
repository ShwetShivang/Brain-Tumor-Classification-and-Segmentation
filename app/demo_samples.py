"""Deterministic image integrity demonstrations for the sample picker."""
from io import BytesIO

import numpy as np
from PIL import Image

from src.inference import decode_upload


# Preferred display slices per class (re-screened on every request; no pass is assumed).
PREFERRED_SLICES = {
    "glioma": ("Te-gl_10.jpg", "Te-gl_100.jpg", "Te-gl_104.jpg"),
    "meningioma": ("Te-aug-me_1.jpg", "Te-aug-me_10.jpg", "Te-aug-me_100.jpg"),
    "notumor": ("Te-no_10.jpg", "Te-no_100.jpg", "Te-no_101.jpg"),
    "pituitary": ("Te-pi_1.jpg", "Te-pi_10.jpg", "Te-pi_100.jpg"),
}


def sample_paths(directory):
    for folder in sorted(directory.glob("*")):
        if folder.name not in PREFERRED_SLICES or not folder.is_dir():
            continue
        preferred = dict.fromkeys(folder / name for name in PREFERRED_SLICES[folder.name])
        paths = sorted(folder.glob("*.jpg"))
        ordered = [p for p in preferred if p in paths]
        ordered.extend(p for p in paths if p not in preferred)
        yield from ordered[:3]


def rejection_samples(source):
    rgb = decode_upload(source)
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    grayscale = np.repeat(gray[..., None], 3, axis=2)

    tinted = grayscale.copy()
    tinted[..., 0] = np.clip(gray.astype(np.int16) + 40, 0, 255)
    bright_border = np.maximum(grayscale, 65)
    flat = np.full_like(grayscale, 25)

    demos = {}
    for label, image in (
        ("Rejection demo / Color tint", tinted),
        ("Rejection demo / Bright border", bright_border),
        ("Rejection demo / Removed contrast", flat),
    ):
        stream = BytesIO()
        Image.fromarray(image).save(stream, format="PNG")
        demos[label] = stream.getvalue()
    return demos
