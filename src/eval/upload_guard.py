"""Reference-free screening of MRI slice uploads before research inference.

The guard runs two stages and reports every check it performed:

1. Input validation (no model required): decoding, size, contrast, channel
   consistency and a dark-border check for skull-stripped axial slices.
2. Robustness screen (three CNN signals, thresholds frozen on a calibration split):
   * logit squeeze drift: largest change of any CNN logit when the image is
     bit-depth reduced, 3x3 median filtered or JPEG re-encoded (q80);
   * confidence margin: top-1 minus runner-up logit (unusually low = suspicious);
   * noise margin collapse: relative drop of that margin under small Gaussian
     noise (sigma in 8-bit units, fixed seed, so decisions are reproducible).
   An optional CNN/ViT agreement check runs when a ViT checkpoint is available.

The screen only decides pass or block. It does not feed the classifier.

A reference-free screen can only say that a score is unstable in a way that
is typical of adversarial perturbations. It cannot establish that an attacker
modified the scan.
"""
from dataclasses import asdict, dataclass, field
import time

import cv2
import numpy as np
import torch

from src.inference import decode_upload

INVALID_INPUT = "INVALID_INPUT"
ADVERSARIAL_SUSPECTED = "ADVERSARIAL_SUSPECTED"
SCREENING_UNAVAILABLE = "SCREENING_UNAVAILABLE"
SCREENING_PASSED = "SCREENING_PASSED"
OUTCOME_TITLES = {
    INVALID_INPUT: "Invalid input",
    ADVERSARIAL_SUSPECTED: "Adversarial perturbation suspected",
    SCREENING_UNAVAILABLE: "Screening unavailable",
    SCREENING_PASSED: "Screening passed",
}
# Robustness signals and the direction that is suspicious (used for calibration).
SIGNALS = {"logit_squeeze_drift": "high", "confidence_margin": "low", "noise_margin_collapse": "high"}


@dataclass
class Check:
    name: str
    stage: str  # input_validation | robustness
    status: str  # passed | failed | unavailable
    detail: str
    value: float | None = None
    threshold: float | None = None

    def as_dict(self):
        return asdict(self)


@dataclass
class Inspection:
    status: str
    checks: list[Check] = field(default_factory=list)
    image: np.ndarray | None = None
    scores: np.ndarray | None = None  # CNN probabilities of the original image
    vit_scores: np.ndarray | None = None
    timings_ms: dict = field(default_factory=dict)

    @property
    def passed(self):
        return self.status == SCREENING_PASSED

    @property
    def failures(self):
        return [c.detail for c in self.checks if c.status in ("failed", "unavailable") and
                (c.status == "failed" or self.status == SCREENING_UNAVAILABLE)]

    def _value(self, name):
        return next((c.value for c in self.checks if c.name == name), None)

    @property
    def signals(self):
        return {c.name: c.value for c in self.checks if c.stage == "robustness" and c.value is not None}

    @property
    def consensus_l1(self):
        return self._value("cnn_vit_agreement")

    @property
    def top1_disagreement(self):
        if self.vit_scores is None or self.scores is None:
            return None
        return bool(self.scores.argmax() != self.vit_scores.argmax())

    def summary(self):
        """JSON-safe description of the decision (no pixel data)."""
        return {
            "decision": self.status,
            "title": OUTCOME_TITLES[self.status],
            "failures": self.failures,
            "checks": [c.as_dict() for c in self.checks],
            "signals": self.signals,
            "consensus_l1": self.consensus_l1,
            "top1_disagreement": self.top1_disagreement,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
        }


def quantize(image):
    return (np.rint(image.astype(np.float32) / 17) * 17).astype(np.uint8)


def jpeg_roundtrip(image, quality=80):
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG re-encoding failed.")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def squeeze_variants(image):
    return [quantize(image), cv2.medianBlur(image, 3), jpeg_roundtrip(image)]


def probabilities(scores):
    scores = np.asarray(scores, dtype=float)
    if (scores.shape != (4,) or not np.isfinite(scores).all() or
            (scores < 0).any() or not np.isclose(scores.sum(), 1, atol=1e-3)):
        raise ValueError("Invalid probability vector from classifier.")
    return scores


def validate_input(uploaded_image):
    """Return (image or None, checks). Runs no model."""
    checks = []
    try:
        image = decode_upload(uploaded_image) if isinstance(uploaded_image, bytes) else np.asarray(uploaded_image)
    except (ValueError, OSError, cv2.error) as exc:
        return None, [Check("decode", "input_validation", "failed", str(exc))]
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return None, [Check("decode", "input_validation", "failed", "Expected an 8-bit grayscale or RGB image.")]
    checks.append(Check("decode", "input_validation", "passed", "Decoded as 8-bit RGB."))
    height, width = image.shape[:2]

    def add(name, ok, detail, value, threshold):
        checks.append(Check(name, "input_validation", "passed" if ok else "failed", detail, float(value), threshold))

    shortest = min(height, width)
    add("min_dimension", shortest >= 128,
        f"Shortest side is {shortest} px (minimum 128 px).", shortest, 128)
    if shortest < 128:
        # The remaining statistics are not meaningful for tiny images.
        return None, checks
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    std = float(gray.std())
    add("grayscale_contrast", std >= 10,
        f"Grayscale standard deviation is {std:.1f} (minimum 10).", std, 10)
    spread = int((image.max(axis=2).astype(np.int16) - image.min(axis=2)).max())
    add("channel_consistency", spread <= 6,
        f"RGB channels differ by up to {spread} intensity levels (maximum 6).", spread, 6)
    dy, dx = max(1, round(height * .08)), max(1, round(width * .08))
    border = np.ones(gray.shape, dtype=bool)
    border[dy:-dy, dx:-dx] = False
    border_mean = float(gray[border].mean())
    add("dark_border", border_mean <= 45,
        f"Mean intensity of the outer 8% border is {border_mean:.1f} (maximum 45).", border_mean, 45)
    if any(c.status == "failed" for c in checks):
        return None, checks
    return image, checks


def guard_from_config(security, classifier=None, vit_scores=None, **kwargs):
    """Build the screen from the ``upload_security`` config block."""
    noise = None
    if classifier is not None and hasattr(classifier, "noisy_logits"):
        sigma, samples = security.get("noise_sigma", 2.0), security.get("noise_samples", 16)
        noise = lambda image: classifier.noisy_logits(image, sigma, samples)  # noqa: E731
    return MRIUploadGuard(
        getattr(classifier, "scores", None), vit_scores,
        logit_drift_threshold=security.get("logit_drift_threshold", 13.35),
        min_confidence_margin=security.get("min_confidence_margin", 3.09),
        noise_collapse_threshold=security.get("noise_collapse_threshold", 2.17),
        model_disagreement_threshold=security.get("model_disagreement_threshold", 0.35),
        require_model_agreement=security.get("require_model_agreement", False),
        cnn_batch_logits=getattr(classifier, "logits_batch", None), cnn_noise_logits=noise, **kwargs)


def margin(logits, k):
    logits = np.asarray(logits, dtype=float)
    return logits[..., k] - np.delete(logits, k, axis=-1).max(axis=-1)


class MRIUploadGuard:
    def __init__(self, cnn_scores=None, vit_scores=None, *, logit_drift_threshold=13.35,
                 min_confidence_margin=3.09, noise_collapse_threshold=2.17, model_disagreement_threshold=0.35,
                 require_model_agreement=False, cnn_batch_logits=None, cnn_noise_logits=None,
                 unavailable_reason=None, vit_unavailable_reason=None):
        """cnn_batch_logits(images) -> logits. cnn_scores(image) -> probabilities is accepted as a
        fallback (log-probabilities are valid logits). cnn_noise_logits(image) -> (n, 4) logits."""
        self.cnn_scores = cnn_scores
        self.cnn_batch_logits = cnn_batch_logits
        self.cnn_noise_logits = cnn_noise_logits
        self.vit_scores = vit_scores
        self.logit_drift_threshold = float(logit_drift_threshold)
        self.min_confidence_margin = float(min_confidence_margin)
        self.noise_collapse_threshold = float(noise_collapse_threshold)
        self.consensus_threshold = float(model_disagreement_threshold)
        self.require_model_agreement = bool(require_model_agreement)
        self.unavailable_reason = unavailable_reason or "CNN checkpoint unavailable."
        self.vit_unavailable_reason = vit_unavailable_reason or "ViT checkpoint unavailable."
        if not 0 <= self.consensus_threshold <= 2:
            raise ValueError("The CNN/ViT L1 threshold must lie between 0 and 2.")

    @property
    def thresholds(self):
        return {"logit_drift_threshold": self.logit_drift_threshold,
                "min_confidence_margin": self.min_confidence_margin,
                "noise_collapse_threshold": self.noise_collapse_threshold,
                "model_disagreement_threshold": self.consensus_threshold,
                "require_model_agreement": self.require_model_agreement}

    def _logits_many(self, images):
        if self.cnn_batch_logits is not None:
            logits = np.asarray(self.cnn_batch_logits(images), dtype=float)
            if logits.shape != (len(images), 4) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits from classifier.")
            return logits
        return np.log(np.clip([probabilities(self.cnn_scores(image)) for image in images], 1e-12, 1))

    @torch.no_grad()
    def inspect(self, uploaded_image):
        start = time.perf_counter()
        image, checks = validate_input(uploaded_image)
        timings = {"input_validation": (time.perf_counter() - start) * 1e3}
        if image is None:
            return Inspection(INVALID_INPUT, checks, timings_ms=timings)

        def unavailable(reason, name="cnn_screen"):
            checks.append(Check(name, "robustness", "unavailable", reason))
            timings["total"] = (time.perf_counter() - start) * 1e3
            return Inspection(SCREENING_UNAVAILABLE, checks, image=image, timings_ms=timings)

        if self.cnn_scores is None and self.cnn_batch_logits is None:
            return unavailable(self.unavailable_reason)
        if self.require_model_agreement and self.vit_scores is None:
            return unavailable(self.vit_unavailable_reason + " Model agreement is required by configuration.",
                               "cnn_vit_agreement")
        flagged = False

        def add(name, ok, detail, value, threshold):
            nonlocal flagged
            flagged |= not ok
            checks.append(Check(name, "robustness", "passed" if ok else "failed", detail, float(value), threshold))

        t = time.perf_counter()
        try:
            logits = self._logits_many([image, *squeeze_variants(image)])
            noisy = np.asarray(self.cnn_noise_logits(image), dtype=float) if self.cnn_noise_logits else None
        except (ValueError, RuntimeError, cv2.error) as exc:
            return unavailable(f"Classifier runtime error: {exc}")
        timings["cnn_signals"] = (time.perf_counter() - t) * 1e3
        z0 = logits[0]
        k = int(z0.argmax())
        drift = float(np.abs(logits[1:] - z0).max())
        add("logit_squeeze_drift", drift <= self.logit_drift_threshold,
            f"Largest CNN logit change under bit-depth, median and JPEG squeezing is {drift:.2f} "
            f"(maximum {self.logit_drift_threshold:.2f}).", drift, self.logit_drift_threshold)
        m0 = float(margin(z0, k))
        add("confidence_margin", m0 >= self.min_confidence_margin,
            f"Top-1 minus runner-up logit is {m0:.2f} (minimum {self.min_confidence_margin:.2f}).",
            m0, self.min_confidence_margin)
        if noisy is None:
            checks.append(Check("noise_margin_collapse", "robustness", "unavailable",
                                "Noise stability check not configured for this classifier."))
        else:
            collapse = float(1 - np.median(margin(noisy, k)) / max(m0, 1e-6))
            add("noise_margin_collapse", collapse <= self.noise_collapse_threshold,
                f"Under small Gaussian noise the margin falls by {collapse:.2f} of its clean value "
                f"(maximum {self.noise_collapse_threshold:.2f}).", collapse, self.noise_collapse_threshold)
        raw = np.exp(z0 - z0.max())
        raw = raw / raw.sum()
        vit = None
        if self.vit_scores is None:
            checks.append(Check("cnn_vit_agreement", "robustness", "unavailable",
                                self.vit_unavailable_reason + " Agreement check not run."))
        else:
            t = time.perf_counter()
            try:
                vit = probabilities(self.vit_scores(image))
            except (ValueError, RuntimeError) as exc:
                return unavailable(f"ViT runtime error: {exc}", "cnn_vit_agreement")
            timings["model_agreement"] = (time.perf_counter() - t) * 1e3
            distance = float(np.abs(raw - vit).sum())
            same = bool(raw.argmax() == vit.argmax())
            add("cnn_vit_agreement", same and distance <= self.consensus_threshold,
                f"CNN/ViT score L1 {distance:.3f} (maximum {self.consensus_threshold:.3f}); "
                f"top classes {'agree' if same else 'disagree'}.", distance, self.consensus_threshold)
        timings["total"] = (time.perf_counter() - start) * 1e3
        return Inspection(ADVERSARIAL_SUSPECTED if flagged else SCREENING_PASSED, checks,
                          image=image, scores=raw, vit_scores=vit, timings_ms=timings)
