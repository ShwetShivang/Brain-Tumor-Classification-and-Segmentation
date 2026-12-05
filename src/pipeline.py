"""Single enforcement point for the upload pipeline.

Every entry point (FastAPI, Streamlit, report CLI) calls ``analyze``. It runs
input validation and the robustness screen first. Only a passing screen
releases the classification and triggers Grad-CAM, U-Net segmentation and
report generation.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import RLock
import time

import cv2
import numpy as np
import torch
import yaml

from src.eval.upload_guard import (ADVERSARIAL_SUSPECTED, INVALID_INPUT, OUTCOME_TITLES, SCREENING_PASSED,
                                   SCREENING_UNAVAILABLE, guard_from_config)
from src.inference import CLASSES, Classifier

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
CONFIG = ROOT / "configs/base.yaml"
FIXTURE_MANIFEST = ROOT / "data/benchmarks/nickparvar_adversarial/manifest.json"
KNOWN_ADVERSARIAL = "KNOWN_ADVERSARIAL_TEST_IMAGE"
TITLES = {**OUTCOME_TITLES, KNOWN_ADVERSARIAL: "Known adversarial test image"}
HTTP_STATUS = {INVALID_INPUT: 422, ADVERSARIAL_SUSPECTED: 409, KNOWN_ADVERSARIAL: 409,
               SCREENING_UNAVAILABLE: 503, SCREENING_PASSED: 200}
SEGMENTATION_NOTE = (
    "Tumor region from a U-Net trained on hand-drawn tumor masks of contrast-enhanced T1 slices (Figshare) plus "
    "healthy Nickparvar slices. On unseen patients it overlaps the expert mask with Dice 0.77 on average (median 0.88; "
    "meningioma 0.91, pituitary 0.80, glioma 0.65), finds the tumor on 94% of tumor slices, and marks something on "
    "0.25% of healthy scans (results/localization/localization.json). Research output: the outline is not a "
    "clinical measurement.")
GRAD_CAM_DESCRIPTION = (
    "Grad-CAM weights the CNN's final post-activation feature maps (bn2, 7x7) by the gradient of the predicted-class "
    "score. It shows what the classifier used, not where the tumor is: against expert masks on unseen patients its "
    "hottest point falls inside the tumor on only 3.8% of slices (pointing at the image center scores 20.7%), so "
    "the classifier relies largely on context outside the tumor. Use the U-Net tumor region for location.")


@lru_cache(maxsize=16)
def _sha256(path, mtime, size):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path):
    stat = Path(path).stat()
    return _sha256(str(path), stat.st_mtime_ns, stat.st_size)


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


@dataclass
class Component:
    name: str
    checkpoint: Path
    model: object = None
    reason: str | None = None
    architecture: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def available(self):
        return self.model is not None

    def describe(self):
        info = {"available": self.available, "checkpoint": relative(self.checkpoint)}
        if self.available:
            info.update(architecture=self.architecture, sha256=file_sha256(self.checkpoint),
                        size_bytes=self.checkpoint.stat().st_size, **self.metadata)
        else:
            info["reason"] = self.reason
        return info


def _load_optional(name, path, factory, device):
    if not path.is_file():
        return Component(name, path, reason=f"Checkpoint not found: {relative(path)}")
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = factory(saved["config"]["model"])
        model.load_state_dict(saved["model_state_dict"])
        return Component(name, path, model.to(device).eval(), architecture=str(saved["config"]["model"].get(
            "name", saved["config"]["model"].get("encoder"))), metadata={"epoch": saved.get("epoch")})
    except Exception as exc:  # corrupt or incompatible checkpoint -> unavailable, not a crash
        return Component(name, path, reason=f"Checkpoint failed to load: {exc}")


class Runtime:
    """Loads checkpoints once and holds the configured gate."""

    def __init__(self, checkpoints=CHECKPOINTS, config_path=CONFIG, fixture_manifest=FIXTURE_MANIFEST,
                 classifier=None, vit=None, unet=None):
        self.lock = RLock()
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf8"))
        security = self.config.get("upload_security", {})
        cnn_path = Path(checkpoints) / "cnn_best.pth"
        if classifier is None and cnn_path.is_file():
            try:
                classifier = Classifier(cnn_path)
            except Exception as exc:  # corrupt or incompatible checkpoint -> unavailable, not a crash
                self.cnn = Component("cnn", cnn_path, reason=f"Checkpoint failed to load: {exc}")
                classifier = None
        self.classifier = classifier
        if classifier is not None:
            self.cnn = Component("cnn", Path(getattr(classifier, "checkpoint", cnn_path)), classifier,
                                 architecture=getattr(classifier, "architecture", None),
                                 metadata=dict(getattr(classifier, "metadata", {})))
        elif not hasattr(self, "cnn"):
            self.cnn = Component("cnn", cnn_path, reason=f"Checkpoint not found: {relative(cnn_path)}")
        device = getattr(classifier, "device", torch.device("cpu"))
        if vit is None:
            from src.models.vit import BrainTumorViT
            vit = _load_optional("vit", Path(checkpoints) / "vit_best.pth",
                                 lambda cfg: BrainTumorViT(model_name=cfg["name"], pretrained=False), device)
        if unet is None:
            from src.models.unet import BrainTumorUNet
            unet = _load_optional("unet", Path(checkpoints) / "unet_best.pth",
                                  lambda cfg: BrainTumorUNet(encoder_name=cfg["encoder"], encoder_pretrained=False),
                                  device)
        self.vit, self.unet = vit, unet
        # The agreement threshold is not part of the frozen calibration, so the check is opt-in.
        use_agreement = bool(security.get("model_agreement_check", False) or security.get("require_model_agreement"))
        self.guard = guard_from_config(
            security, classifier, self.vit_probabilities if (use_agreement and self.vit.available and classifier is not None)
            else None, unavailable_reason=self.cnn.reason,
            vit_unavailable_reason=self.vit.reason if not self.vit.available or use_agreement else
            "CNN/ViT agreement check disabled (upload_security.model_agreement_check: false; threshold not calibrated).")
        self.threshold_provenance = security.get("threshold_provenance", "Not calibrated")
        self.fixtures = {}
        if Path(fixture_manifest).is_file():
            manifest = json.loads(Path(fixture_manifest).read_text(encoding="utf8"))
            self.fixtures = {item["sha256"]: item for item in manifest.get("fixtures", [])}
            self.fixture_benchmark = {k: manifest.get(k) for k in ("benchmark", "threat_model", "generated_utc")}

    # -- model helpers -------------------------------------------------
    def tensor(self, image):
        model = self.classifier
        return model.transform(image=image)["image"].unsqueeze(0).to(model.device)

    @torch.no_grad()
    def vit_probabilities(self, image):
        return self.vit.model(self.tensor(image)).softmax(1)[0].cpu().tolist()

    def grad_cam(self, image, label):
        from captum.attr import LayerAttribution, LayerGradCam
        from src.explain.grad_cam import get_target_layer
        model = self.classifier
        x = self.tensor(image)
        with torch.enable_grad():
            net = model.model.model if hasattr(model.model, "model") else None
            # Post-activation feature maps (bn2 = BatchNorm + SiLU) are the standard Grad-CAM target and scored best
            # against tumor masks (results/localization); conv_head (pre-activation) is the fallback.
            layer = net.bn2 if net is not None and hasattr(net, "bn2") else get_target_layer(model.model, model.model.model_name)
            cam = LayerGradCam(model.model, layer)
            attr = cam.attribute(x.requires_grad_(), label, relu_attributions=True)
        heat = LayerAttribution.interpolate(attr, image.shape[:2], interpolate_mode="bilinear")
        heat = heat[0, 0].detach().cpu().numpy()
        if not np.isfinite(heat).all() or heat.max() <= 0:
            return None
        return heat / heat.max()

    @torch.no_grad()
    def segment(self, image):
        if not self.unet.available:
            return None
        from src.data.figshare_segmentation import preprocess  # the exact function used to build the training data
        gray = preprocess(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 255
        x = torch.from_numpy(gray)[None, None].to(self.classifier.device)
        mask = (self.unet.model(x)[0, 0] > 0).byte().cpu().numpy()
        return cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    @torch.no_grad()
    def patch_attention(self, image):
        if not self.vit.available:
            return None
        attention = self.vit.model.model.blocks[-1].attn
        captured = []
        hook = attention.qkv.register_forward_hook(lambda module, inputs, output: captured.append(output))
        try:
            self.vit_probabilities(image)
        finally:
            hook.remove()
        qkv = captured[0].reshape(1, -1, 3, attention.num_heads, attention.head_dim)
        q, k, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((attention.q_norm(q)[:, :, :1] * attention.scale)
                   @ attention.k_norm(k).transpose(-2, -1)).softmax(-1)
        grid = weights[0, :, 0, -196:].mean(0)
        return (grid / grid.max().clamp_min(1e-12)).cpu().tolist()

    def components(self):
        return {"cnn": self.cnn.describe(), "vit": self.vit.describe(), "unet": self.unet.describe()}

    def preprocessing(self):
        size = getattr(self.classifier, "image_size", 224)
        steps = {
            "decode": "JPEG or PNG (max 10 MiB, 16 MP) decoded with OpenCV to 8-bit RGB; grayscale replicated to 3 channels",
            "classifier_input": f"Resize to {size}x{size} (bilinear), ImageNet mean/std normalization",
        }
        if self.unet.available:
            steps["segmentation_input"] = "Grayscale, 1-99th percentile intensity scaling, resize to 256x256"
        return steps


@lru_cache(maxsize=1)
def get_runtime():
    return Runtime()


@dataclass
class Analysis:
    gate: dict
    image: np.ndarray | None = None
    scores: dict | None = None
    vit_scores: dict | None = None
    heatmap: np.ndarray | None = None
    mask: np.ndarray | None = None
    attention: list | None = None
    report: dict | None = None

    @property
    def released(self):
        return self.gate["decision"] == SCREENING_PASSED

    @property
    def http_status(self):
        return HTTP_STATUS[self.gate["decision"]]


def screen(data, runtime=None):
    """Run input validation, the robustness screen and the fixture lookup. Releases nothing."""
    runtime = runtime or get_runtime()
    digest = hashlib.sha256(data).hexdigest()
    with runtime.lock:
        inspection = runtime.guard.inspect(data)
    fixture = runtime.fixtures.get(digest)
    decision = inspection.status
    if fixture is not None and fixture.get("kind") == "adversarial":
        decision = KNOWN_ADVERSARIAL
    summary = inspection.summary()
    gate = {
        "decision": decision, "title": TITLES[decision], "screen_decision": inspection.status,
        "message": "; ".join(summary["failures"]) or None,
        "checks": summary["checks"], "signals": summary["signals"],
        "consensus_l1": summary["consensus_l1"], "top1_disagreement": summary["top1_disagreement"],
        "thresholds": runtime.guard.thresholds, "threshold_provenance": runtime.threshold_provenance,
        "components": runtime.components(), "timings_ms": summary["timings_ms"],
        "image_sha256": digest, "benchmark_fixture": fixture,
        "limitation": "A reference-free screen measures score instability; it cannot establish that "
                      "an attacker modified the scan.",
    }
    if decision == KNOWN_ADVERSARIAL:
        gate["message"] = (f"Labeled benchmark fixture: {fixture['attack']} at L-inf {fixture['epsilon']}/255 "
                           f"against {fixture['target_checkpoint']}. Reference-free screen result: "
                           f"{TITLES[inspection.status]}.")
    return inspection, gate


def analyze(data, *, source="upload", runtime=None, reference_mask=None):
    """Stage 1: robustness screen (pass/block only). Stage 2: the unchanged classification pipeline.

    The screen never feeds values into classification, Grad-CAM or segmentation;
    it only decides whether those stages run.
    """
    runtime = runtime or get_runtime()
    started = time.perf_counter()
    with runtime.lock:
        inspection, gate = screen(data, runtime)            # Stage 1
        if gate["decision"] != SCREENING_PASSED:
            return Analysis(gate)
        analysis = classify_and_explain(runtime, inspection.image, gate, source, reference_mask)  # Stage 2
        gate["timings_ms"]["pipeline_total"] = round((time.perf_counter() - started) * 1e3, 2)
        return analysis


def classify_and_explain(runtime, image, gate, source, reference_mask=None):
    """The project's original pipeline: CNN classification, ViT, Grad-CAM, U-Net, report."""
    from src.report.llm_report import build_report, tumor_findings
    scores = np.asarray(runtime.classifier.scores(image), dtype=float)
    label = int(np.argmax(scores))
    vit = runtime.vit_probabilities(image) if runtime.vit.available else None
    heatmap = runtime.grad_cam(image, label)
    # The tumor region is drawn only when the CNN predicts a tumor class, so the two outputs never contradict
    # each other; the U-Net itself marks 0.25% of healthy test scans (results/localization).
    skip_seg = CLASSES[label] == "notumor"
    mask = None if skip_seg else runtime.segment(image)
    attention = runtime.patch_attention(image)
    dice = iou = None
    if mask is not None and reference_mask is not None:
        ref = np.asarray(reference_mask).astype(bool)
        if ref.shape != mask.shape:
            raise ValueError("Reference mask dimensions must match the image.")
        pred = mask.astype(bool)
        inter, union = (pred & ref).sum(), (pred | ref).sum()
        dice = float(2 * inter / max(pred.sum() + ref.sum(), 1))
        iou = float(inter / max(union, 1))
    report = build_report(
        image=image, sha256=gate["image_sha256"], scores=scores, gate=gate, components=runtime.components(),
        preprocessing=runtime.preprocessing(), source=source,
        grad_cam={"available": heatmap is not None, "target_class": CLASSES[label], "layer": "bn2",
                  "description": GRAD_CAM_DESCRIPTION if heatmap is not None else
                  "No positive Grad-CAM attribution was produced for this image."},
        segmentation={"available": mask is not None,
                      "reason": None if mask is not None else (
                          "CNN predicted no tumor; U-Net overlay not produced." if skip_seg and runtime.unet.available
                          else runtime.unet.reason),
                      "domain_note": SEGMENTATION_NOTE if runtime.unet.available else None,
                      "findings": None if mask is None else tumor_findings(mask, image),
                      "dice": dice, "iou": iou,
                      "reference_mask": "supplied" if dice is not None else "No reference mask supplied"},
        device=str(getattr(runtime.classifier, "device", "cpu")),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), vit_scores=vit)
    return Analysis(gate, image, dict(zip(CLASSES, map(float, scores))),
                    dict(zip(CLASSES, map(float, vit))) if vit is not None else None,
                    heatmap, mask, attention, report)
