"""Randomized smoothing for the resized RGB input of the baseline CNN."""
import torch
from scipy.stats import beta, norm

SAMPLES = 128
SIGMA = 0.04
ALPHA = 0.01
REQUIRED_RADIUS = 0.025


@torch.inference_mode()
def certify(classifier, image, candidate):
    # The clean prediction selects a fixed class before any noise draws.
    # Add noise in [0, 1] RGB units before normalization. Clipping is part
    # of the base classifier extended to inputs outside the image range.
    x = classifier.transform(image=image)["image"].to(classifier.device)
    mean = x.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = x.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    rgb = x * std + mean
    votes = torch.zeros((), device=x.device, dtype=torch.long)
    for start in range(0, SAMPLES, 16):
        shape = (min(16, SAMPLES - start), *rgb.shape)
        noisy = (rgb + SIGMA * torch.randn(shape, device=x.device)).clamp(0, 1)
        predicted = classifier.model((noisy - mean) / std).argmax(1)
        votes += (predicted == candidate).sum()
    count = votes.item()
    lower = float(beta.ppf(ALPHA, count, SAMPLES - count + 1)) if count else 0.0
    radius = SIGMA * float(norm.ppf(lower)) if lower > 0.5 else 0.0
    return {"votes": count, "samples": SAMPLES, "sigma": SIGMA, "confidence": 1 - ALPHA,
            "l2_radius": radius, "required_radius": REQUIRED_RADIUS,
            "input_space": "Resized RGB scaled to [0, 1]"}
