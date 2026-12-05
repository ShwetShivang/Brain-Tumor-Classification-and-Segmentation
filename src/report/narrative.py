"""Radiology-style research report for one analysed MRI slice, drafted with a local LLM.

Layout follows a structured radiology report: study information, technique, key images,
findings, quantitative results, impression, recommendation, input-quality screening,
models and limitations, and a review-status block.

Only **Findings** and **Impression** are written by the LLM. Every other section is
filled deterministically from the structured report. The LLM never sees the image: it
receives a list of facts built from the report JSON (scores, U-Net tumor-region
measurements, screening outcome, limitations). Every number in its draft must appear in
that list (exactly, or the same value rounded to fewer decimals); otherwise the draft is
rejected, the model gets one retry with the offending numbers named, and if that also
fails deterministic Findings/Impression text is used. So the prose either restates
measured values or is not shown.

The report never invents patient, referrer, hospital or radiologist details: fields the
upload does not carry are stated as not recorded, and the status is always
"preliminary, automated, not reviewed by a radiologist".

Backend: Ollama's HTTP API (``/api/chat``), configured under ``report_llm`` in
configs/base.yaml. The default model runs on the RTX laptop. From another machine, forward a
port and point the app at it: ``ssh -N -L 11435:127.0.0.1:11434 gpu-laptop`` and
``NEUROLENS_LLM_URL=http://127.0.0.1:11435``.
"""
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
import re
import time
import urllib.error
import urllib.request

from src.report.llm_report import SCHEMA

DEFAULTS = {"enabled": True, "backend": "ollama", "url": "http://127.0.0.1:11434", "model": "qwen3:8b",
            "temperature": 0.2, "max_tokens": 1536, "context_tokens": 8192, "timeout_s": 300, "retries": 1}
SECTIONS = ["Findings", "Impression"]
CHECK_NAMES = {"cnn_vit_agreement": "CNN/ViT agreement"}
CLASS_NAMES = {"glioma": "glioma", "meningioma": "meningioma", "pituitary": "pituitary tumor", "notumor": "no tumor"}
TITLE = "Brain MRI: AI-Assisted Analysis Report"
STATUS = "PRELIMINARY: automated research output, not reviewed by a radiologist"
DISCLAIMER = ("Research use only. Produced automatically by the Brain Tumor Classification and Segmentation research software. This is not a clinical "
              "diagnosis, has not been reviewed by a radiologist, and must not guide treatment.")
RECOMMENDATION = ("Correlate with the complete MRI examination (all sequences and planes) and the clinical history. "
                  "Review by a qualified radiologist or neuroradiologist is required before any clinical use of this "
                  "output.")
SYSTEM_PROMPT = f"""You draft the FINDINGS and IMPRESSION sections of an automated research report on one brain MRI
slice, in the concise, formal style of a radiology report. You are given FACTS produced by the software.
Write Markdown with exactly two second-level headings, in this order: ## Findings, then ## Impression.

Findings: one or two short paragraphs covering, in this order: the AI classification with its probability and
confidence band; whether the ViT second opinion agrees; the AI-marked tumor region (number of regions, position,
extent and area exactly as given) or that none was marked; and that the input-quality screen passed.
Impression: two to four bullet points ("- "), most important first. Start with the AI classification, phrased as
model output (for example "AI classification most consistent with ..."). The last bullet must say the result requires
review by a qualified radiologist and is not a clinical diagnosis.

Rules:
- Use only the FACTS. Describe positions only in image coordinates as given (for example "image-right"), never as
  patient left/right, lobes, or named anatomical structures. Never give sizes in mm or cm.
- Do not add MRI sequences, enhancement patterns, edema, mass effect, patient details, grading, prognosis,
  differential diagnoses, treatment or follow-up advice, or anything else the FACTS do not state.
- Copy every number exactly as written in the FACTS. Do not calculate, convert, round or invent numbers. Do not
  number headings or list items.
- A check whose status is "unavailable" was not run: never describe the image as having passed it.
- Write natural clinical sentences; do not copy the FACTS' labels, colons or semicolon lists verbatim.
- No greeting, no closing remarks, no text outside the two sections."""


def pct(x):
    return f"{100 * x:.2f}%"


def num(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def confidence_band(p):
    return "high" if p >= 0.9 else "moderate" if p >= 0.7 else "low"


def when(timestamp):
    try:
        return datetime.fromisoformat(timestamp).strftime("%d %b %Y, %H:%M UTC")
    except (TypeError, ValueError):
        return str(timestamp)


def _findings(report):
    return report["explanations"]["segmentation"].get("findings")


def _screen_summary(gate):
    done = [c for c in gate["checks"] if c["status"] != "unavailable"]
    passed = [c for c in done if c["status"] == "passed"]
    skipped = [c["name"] for c in gate["checks"] if c["status"] == "unavailable"]
    return len(passed), len(done), skipped


def facts(report):
    """Plain-text fact list (the only source the LLM may use)."""
    cls, gate, img = report["classification"], report["gate"], report["image"]
    ranked = sorted(cls["probabilities"].items(), key=lambda kv: -kv[1])
    top = ranked[0][1]
    out = [f"Report identifier: {img['identifier']}",
           f"Study: a single 2D brain MRI slice, {img['width']} x {img['height']} pixels; sequence, plane and patient "
           "orientation are not recorded in the upload (the classifiers were trained on contrast-enhanced "
           "T1-weighted slices)",
           f"CNN highest-scoring class: {CLASS_NAMES[cls['predicted_class']]} at {pct(top)} "
           f"({confidence_band(top)} confidence)",
           "CNN class probabilities (softmax, not calibrated risk): "
           + "; ".join(f"{CLASS_NAMES[c]} {pct(p)}" for c, p in ranked)]
    second = cls.get("second_opinion")
    if second:
        agree = second["predicted_class"] == cls["predicted_class"]
        out.append(f"ViT second-opinion highest-scoring class: {CLASS_NAMES[second['predicted_class']]} at "
                   f"{pct(second['probabilities'][second['predicted_class']])} ({'agrees' if agree else 'disagrees'} "
                   "with the CNN)")
    else:
        out.append("ViT second opinion: not available")
    seg, found = report["explanations"]["segmentation"], _findings(report)
    if found and found["detected"]:
        box = found["bounding_box_px"]
        count = "a single tumor region" if found["regions"] == 1 else f"{found['regions']} separate tumor regions"
        out.append(f"AI-marked tumor region (U-Net): the U-Net marks {count} in the {found['position']}, extending "
                   f"{box['width']} x {box['height']} pixels, with an area of {found['area_px']} pixels "
                   f"({found['area_percent_of_image']}% of the image"
                   + (f"; about {found['area_percent_of_head']}% of the head cross-section"
                      if found.get("area_percent_of_head") else "") + ")")
        out.append(f"Tumor-region note: {found['orientation_note']} {found['physical_size']}")
    elif found:
        out.append("AI-marked tumor region (U-Net): none marked on this slice")
    elif seg["available"]:
        out.append("AI-marked tumor region (U-Net): produced (no measurements recorded)")
    else:
        out.append(f"AI-marked tumor region (U-Net): not produced ({seg['reason']})")
    out.append("Tumor-region model accuracy on unseen patients: Dice 0.77 mean (meningioma 0.91, pituitary 0.80, "
               "glioma 0.65); finds the tumor on 94% of tumor slices")
    out.append("Grad-CAM attention map: shows what the classifier used, not tumor location; not used for findings")
    passed, done, skipped = _screen_summary(gate)
    out.append(f"Upload gate decision: {gate['decision']}; input-quality screen: all {done} checks that ran passed"
               if passed == done else f"Upload gate decision: {gate['decision']}; input-quality screen: {passed} of "
               f"{done} checks passed")
    if skipped:
        out.append("Screening checks not run (switched off): " + ", ".join(CHECK_NAMES.get(s, s) for s in skipped))
    out += [f"Limitation: {item}" for item in report["limitations"]]
    return "\n".join(f"- {line}" for line in out)


def template_sections(report):
    """Deterministic Findings and Impression, used when the LLM is disabled or its drafts fail the check."""
    cls = report["classification"]
    name, top = CLASS_NAMES[cls["predicted_class"]], max(cls["probabilities"].values())
    tumor = cls["predicted_class"] != "notumor"
    second, found = cls.get("second_opinion"), _findings(report)
    findings = [f"The CNN classifier's highest-scoring class is {name} at {pct(top)} ({confidence_band(top)} "
                "confidence band; softmax output, not a calibrated risk)."]
    if second:
        agree = second["predicted_class"] == cls["predicted_class"]
        findings.append(f"The ViT second opinion {'agrees' if agree else 'disagrees'}: "
                        f"{CLASS_NAMES[second['predicted_class']]} at "
                        f"{pct(second['probabilities'][second['predicted_class']])}.")
    if found and found["detected"]:
        box = found["bounding_box_px"]
        count = "a single tumor region" if found["regions"] == 1 else f"{found['regions']} separate tumor regions"
        findings.append(f"The U-Net marks {count} in the {found['position']}, extending "
                        f"{box['width']} x {box['height']} pixels and covering {found['area_percent_of_image']}% "
                        "of the image" + (f" (about {found['area_percent_of_head']}% of the head cross-section)"
                                          if found.get("area_percent_of_head") else "") + ".")
    elif found:
        findings.append("The U-Net marks no tumor region on this slice.")
    elif not tumor:
        findings.append("No tumor region was drawn because the classifier's highest-scoring class is no tumor.")
    passed, done, _ = _screen_summary(report["gate"])
    findings.append(f"The input-quality screen passed (all {done} checks that ran)." if passed == done else
                    f"The input-quality screen passed {passed} of {done} checks.")
    impression = [f"AI classification most consistent with {name} ({pct(top)})."]
    if second and second["predicted_class"] != cls["predicted_class"]:
        impression.append("The two classifiers disagree; treat the classification as uncertain.")
    if found and found["detected"]:
        impression.append(f"AI-marked tumor region in the {found['position']}.")
    impression.append("Requires review by a qualified radiologist; not a clinical diagnosis.")
    return ("## Findings\n" + " ".join(findings) + "\n\n## Impression\n"
            + "\n".join(f"- {line}" for line in impression) + "\n")


_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 16,348,125 -> 16348125
    return _NUMBER.findall(text)


def unsupported_numbers(narrative, source):
    """Numbers in the narrative that are not in the source (exactly, or the same value rounded)."""
    allowed = numbers(source)
    allowed_values = [float(a) for a in allowed]
    bad = []
    for token in numbers(narrative):
        if token in allowed:
            continue
        # A decimal number may be a source value rounded to fewer places (97.4 for 97.42);
        # integers must appear as written, so a rounded "97" or an invented "1" is rejected.
        if "." in token:
            decimals, value = len(token.split(".")[1]), float(token)
            if any(round(a, decimals) == value for a in allowed_values):
                continue
        bad.append(token)
    return sorted(set(bad), key=lambda t: float(t))


def normalize_headings(narrative):
    """Section headings at any level (#, ##, ###, optionally bold) become '## <Section>'."""
    for section in SECTIONS:
        narrative = re.sub(rf"^#{{1,4}}\s*\**\s*{re.escape(section)}\s*\**\s*:?\s*$", f"## {section}",
                           narrative, flags=re.M | re.I)
    return narrative


def missing_sections(narrative):
    return [s for s in SECTIONS if not re.search(rf"^##\s+{re.escape(s)}\s*$", narrative, flags=re.M)]


def section(markdown, name):
    match = re.search(rf"^##\s+{re.escape(name)}\s*$(.*?)(?=^##\s|\Z)", markdown, flags=re.M | re.S)
    return match.group(1).strip() if match else ""


@dataclass
class Narrative:
    markdown: str
    status: str                 # "verified" | "fallback" | "disabled"
    model: str | None = None
    seconds: float = 0.0
    attempts: int = 0
    problems: list = field(default_factory=list)

    def as_dict(self):
        return {"markdown": self.markdown, "status": self.status, "model": self.model,
                "seconds": round(self.seconds, 1), "attempts": self.attempts, "problems": self.problems}


class OllamaBackend:
    def __init__(self, url, model, temperature, max_tokens, context_tokens, timeout_s):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout_s
        self.options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": context_tokens}

    def __call__(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "stream": False, "think": False,
                           "options": self.options}).encode()
        request = urllib.request.Request(f"{self.url}/api/chat", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                reply = json.loads(response.read())
        except urllib.error.HTTPError as exc:  # server reachable, request refused (e.g. model not pulled)
            detail = exc.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Local LLM at {self.url} refused the request ({exc.code}): {detail}. "
                               f"Is '{self.model}' pulled there, and is this the right server?") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise RuntimeError(f"Local LLM unreachable at {self.url} ({exc}). Start it with "
                               r"D:\MNMNMNM\ollama_serve.ps1 on the RTX laptop; from another machine open a tunnel "
                               "(ssh -N -L 11435:127.0.0.1:11434 gpu-laptop) and set NEUROLENS_LLM_URL=http://127.0.0.1:11435") from exc
        text = reply.get("message", {}).get("content", "")
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def backend_from_config(cfg):
    cfg = {**DEFAULTS, **(cfg or {})}
    cfg["url"] = os.environ.get("NEUROLENS_LLM_URL", cfg["url"])  # e.g. an SSH tunnel to the RTX laptop
    if cfg["backend"] != "ollama":
        raise ValueError(f"Unsupported report_llm backend {cfg['backend']!r}")
    return OllamaBackend(cfg["url"], cfg["model"], cfg["temperature"], cfg["max_tokens"], cfg["context_tokens"],
                         cfg["timeout_s"]), cfg


def validate_report(report):
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError(f"Expected a {SCHEMA} report.")
    for key in ("image", "classification", "gate", "explanations", "models", "preprocessing", "limitations"):
        if key not in report:
            raise ValueError(f"Report is missing '{key}'.")


def generate(report, cfg=None, backend=None):
    """Draft Findings/Impression; return a verified LLM draft or the deterministic sections as fallback."""
    validate_report(report)
    cfg = {**DEFAULTS, **(cfg or {})}
    if not cfg["enabled"]:
        return Narrative(template_sections(report), "disabled")
    if backend is None:
        backend, cfg = backend_from_config(cfg)
    source = facts(report)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"FACTS for report {report['image']['identifier']}:\n{source}"}]
    started, problems = time.perf_counter(), []
    for attempt in range(1, cfg["retries"] + 2):
        draft = normalize_headings(backend(messages))
        bad, missing = unsupported_numbers(draft, source), missing_sections(draft)
        if not bad and not missing and draft:
            return Narrative(draft, "verified", cfg["model"], time.perf_counter() - started, attempt)
        problems.append({"attempt": attempt, "unsupported_numbers": bad, "missing_sections": missing})
        messages += [{"role": "assistant", "content": draft},
                     {"role": "user", "content": "Rewrite both sections. "
                      + (f"These numbers are not in the FACTS and must not appear: {', '.join(bad)}. " if bad else "")
                      + (f"Use exactly these Markdown headings: {', '.join('## ' + m for m in missing)}. " if missing else "")
                      + "Copy numbers only exactly as they appear in the FACTS."}]
    return Narrative(template_sections(report), "fallback", cfg["model"], time.perf_counter() - started,
                     cfg["retries"] + 1, problems)


# ----------------------------------------------------------------------------- report content

def study_rows(report):
    img, run = report["image"], report["run"]
    return [("Report ID", img["identifier"]), ("Analysed", when(run["timestamp_utc"])),
            ("Examination", "MRI brain, single 2D slice (uploaded image)"),
            ("Image", f"{img['width']} x {img['height']} px, filename withheld"),
            ("Patient", "Not recorded (anonymised upload)"), ("Clinical indication", "Not provided"),
            ("Sequence / plane", "Not recorded in upload"), ("Reading", "Automated (CNN, ViT, U-Net)")]


def technique(report):
    models = report["models"]
    names = {"cnn": "EfficientNet-B0 CNN classifier", "vit": "ViT-Base/16 second-opinion classifier",
             "unet": "U-Net (ResNet-34) tumor-region segmentation"}
    used = [names.get(k, k) for k, v in models.items() if v.get("available") and k in names]
    return ("One uploaded 2D MRI slice was screened for input quality and manipulation, then analysed with "
            + ", ".join(used) + ". The classifiers were trained on contrast-enhanced T1-weighted slices (Nickparvar "
            "brain-tumor MRI dataset); the tumor-region model on expert-drawn masks (Figshare). Tumor-region "
            "measurements are in pixels and image coordinates.")


def probability_rows(report):
    cls = report["classification"]
    vit = (cls.get("second_opinion") or {}).get("probabilities", {})
    ranked = sorted(cls["probabilities"].items(), key=lambda kv: -kv[1])
    return [(CLASS_NAMES[c].capitalize(), pct(p), pct(vit[c]) if c in vit else "n/a") for c, p in ranked]


def measurement_rows(report):
    found, seg = _findings(report), report["explanations"]["segmentation"]
    if not found:
        return [("Tumor region", "Not produced: " + str(seg.get("reason") or "no measurements recorded"))]
    if not found["detected"]:
        return [("Tumor region", "None marked on this slice")]
    box = found["bounding_box_px"]
    rows = [("Regions marked", str(found["regions"])), ("Position (image coordinates)", found["position"]),
            ("Extent (bounding box)", f"{box['width']} x {box['height']} px"),
            ("Area", f"{found['area_px']} px ({found['area_percent_of_image']}% of image)")]
    if found.get("area_percent_of_head"):
        rows.append(("Share of head cross-section", f"about {found['area_percent_of_head']}%"))
    rows.append(("Physical size", "Not available (no pixel spacing in upload)"))
    return rows


def screening_rows(report):
    label = {"passed": "Passed", "failed": "Failed", "unavailable": "Not run"}
    return [(CHECK_NAMES.get(c["name"], c["name"].replace("_", " ").capitalize()), c["stage"].replace("_", " "),
             label.get(c["status"], c["status"])) for c in report["gate"]["checks"]]


def model_rows(report):
    rows = []
    for name, info in report["models"].items():
        if info.get("available"):
            rows.append((name.upper(), info.get("architecture", ""), f"{info['checkpoint']} "
                         f"(sha256 {str(info.get('sha256', ''))[:12]})"))
        else:
            rows.append((name.upper(), "unavailable", str(info.get("reason"))))
    return rows


def provenance(narrative):
    return {"verified": f"Findings and Impression drafted by the local model {narrative.model} from the measured "
                        f"results; every number was checked against them ({narrative.seconds:.0f} s, attempt "
                        f"{narrative.attempts}). All other sections are generated directly from the measurements.",
            "fallback": f"The local model {narrative.model} did not produce a draft that passed the number check, so "
                        "Findings and Impression were generated directly from the measurements.",
            "disabled": "LLM drafting disabled (report_llm.enabled); all sections generated directly from the "
                        "measurements."}[narrative.status]


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows])


def document(report, narrative):
    """Full Markdown report with the same structure as the PDF."""
    parts = [f"# {TITLE}", f"**Status:** {STATUS}", f"> {DISCLAIMER}",
             "## Study information", _table(["Field", "Value"], study_rows(report)),
             "## Technique", technique(report),
             "## Findings", section(narrative.markdown, "Findings"),
             "## Quantitative results", "**Class probabilities** (softmax, not calibrated risk; confidence band: "
             "high from 90%, moderate from 70%, otherwise low)",
             _table(["Class", "CNN", "ViT (second opinion)"], probability_rows(report)),
             "**AI-marked tumor region (U-Net)**", _table(["Measurement", "Value"], measurement_rows(report)),
             "## Impression", section(narrative.markdown, "Impression"),
             "## Recommendation", RECOMMENDATION,
             "## Input-quality screening",
             f"Decision: **{report['gate']['decision']}**",
             _table(["Check", "Stage", "Result"], screening_rows(report)),
             "## Models", _table(["Model", "Architecture", "Checkpoint"], model_rows(report)),
             "## Limitations", "\n".join(f"- {item}" for item in report["limitations"]),
             "## Review", "Radiologist review: **pending**. This report has not been verified or signed.",
             "---", f"*{provenance(narrative)} Image SHA-256 `{report['image']['sha256']}`.*"]
    return "\n\n".join(parts) + "\n"


# ----------------------------------------------------------------------------- PDF

def decode_image(data_url):
    """PNG/JPEG data URL (or an image array) -> RGBA numpy array (None if missing or unreadable)."""
    import base64
    from io import BytesIO
    import numpy as np
    from PIL import Image
    if isinstance(data_url, np.ndarray):
        a = data_url if data_url.ndim == 3 else np.repeat(data_url[..., None], 3, axis=2)
        return a if a.shape[2] == 4 else np.dstack([a[..., :3], np.full(a.shape[:2], 255, np.uint8)])
    if not data_url or not isinstance(data_url, str) or "," not in data_url:
        return None
    try:
        return np.array(Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGBA"))
    except Exception:  # noqa: BLE001 - a broken image only drops the figure
        return None


def key_images(images):
    """(caption, RGB array) figures: the slice, and the slice with the AI tumor region.

    ``images``: {"scan": data URL or array, "tumor": RGBA overlay data URL or array, or "mask": binary mask}.
    """
    import numpy as np
    images = images or {}
    scan = decode_image(images.get("scan"))
    if scan is None:
        return []
    figures = [("Figure 1. Analysed slice", scan[..., :3])]
    tumor = images.get("tumor")
    if tumor is None and images.get("mask") is not None:
        from src.report.overlay import tumor_overlay
        tumor = tumor_overlay(images["mask"])
    tumor = decode_image(tumor)
    if tumor is not None and tumor.shape[:2] == scan.shape[:2] and tumor[..., 3].any():
        alpha = tumor[..., 3:4].astype(np.float32) / 255
        blended = scan[..., :3] * (1 - alpha) + tumor[..., :3] * alpha
        figures.append(("Figure 2. AI-marked tumor region (U-Net)", blended.astype(np.uint8)))
    return figures


def to_pdf(report, narrative, images=None):
    """Render the report as a structured A4 PDF (reportlab)."""
    from io import BytesIO
    from xml.sax.saxutils import escape
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    ink, accent, line, soft = (colors.HexColor("#17202a"), colors.HexColor("#0b5f73"),
                               colors.HexColor("#c9d3da"), colors.HexColor("#eef4f6"))
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5,
                          textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#4a5965"))
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
    cell_b = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=accent,
                        spaceBefore=10, spaceAfter=4)
    status = ParagraphStyle("status", parent=body, fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.HexColor("#9a3412"))
    width = A4[0] - 3.6 * cm
    rid = report["image"]["identifier"]

    def inline(text):
        text = escape(text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
        return re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", text)

    def heading(text):
        return Paragraph(text.upper(), h2)

    def prose(markdown):
        out, bullets = [], []
        for raw in markdown.splitlines() + [""]:
            s = raw.strip()
            if s.startswith(("- ", "* ")):
                bullets.append(s[2:])
                continue
            if bullets:
                out.append(ListFlowable([ListItem(Paragraph(inline(b), body), leftIndent=10) for b in bullets],
                                        bulletType="bullet", start="\u2022", leftIndent=10))
                bullets = []
            if s:
                out.append(Paragraph(inline(s.lstrip("#").strip()), body))
        return out

    def grid(rows, widths, header=None, zebra=True):
        data = ([[Paragraph(escape(h), cell_b) for h in header]] if header else []) + [
            [Paragraph(escape(str(c)), cell_b if j == 0 and not header else cell) for j, c in enumerate(r)] for r in rows]
        style = [("GRID", (0, 0), (-1, -1), 0.4, line), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), soft))
        table = Table(data, colWidths=[width * w for w in widths], hAlign="LEFT")
        table.setStyle(TableStyle(style))
        return table

    def frame(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setFillColor(accent)
        canvas.rect(0, h - 1.25 * cm, w, 1.25 * cm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 10)
        canvas.drawString(1.8 * cm, h - 0.8 * cm, "Brain Tumor Classification and Segmentation")
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawRightString(w - 1.8 * cm, h - 0.8 * cm, "RESEARCH USE ONLY - NOT FOR DIAGNOSIS")
        canvas.setStrokeColor(line)
        canvas.line(1.8 * cm, 1.5 * cm, w - 1.8 * cm, 1.5 * cm)
        canvas.setFillColor(colors.HexColor("#4a5965"))
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(1.8 * cm, 1.05 * cm, f"Report {rid}  |  Automated research output, not reviewed by a radiologist")
        canvas.drawRightString(w - 1.8 * cm, 1.05 * cm, f"Page {doc.page}")
        canvas.restoreState()

    flow = [Paragraph(TITLE, h1), Paragraph(STATUS, status), Spacer(1, 6)]
    info = study_rows(report)
    pairs = [info[i:i + 2] for i in range(0, len(info), 2)]
    rows = [[Paragraph(escape(a[0]), cell_b), Paragraph(escape(a[1]), cell),
             Paragraph(escape(b[0]), cell_b), Paragraph(escape(b[1]), cell)] for a, b in pairs]
    info_table = Table(rows, colWidths=[width * w for w in (0.17, 0.33, 0.17, 0.33)], hAlign="LEFT")
    info_table.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, line), ("INNERGRID", (0, 0), (-1, -1), 0.3, line),
                                    ("BACKGROUND", (0, 0), (0, -1), soft), ("BACKGROUND", (2, 0), (2, -1), soft),
                                    ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    flow += [info_table, heading("Technique"), Paragraph(escape(technique(report)), body)]

    figures = key_images(images)
    if figures:
        size = min(7.2 * cm, (width - 0.6 * cm) / len(figures))
        cells, captions = [], []
        for caption, array in figures:
            stream = BytesIO()
            PILImage.fromarray(array).save(stream, format="PNG")
            stream.seek(0)
            h, w = array.shape[:2]
            cells.append(Image(stream, width=size if w >= h else size * w / h, height=size if h >= w else size * h / w))
            captions.append(Paragraph(caption, small))
        pics = Table([cells, captions], colWidths=[width / len(figures)] * len(figures), hAlign="LEFT")
        pics.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        flow += [heading("Key images"), pics]

    flow += [heading("Findings"), *prose(section(narrative.markdown, "Findings"))]
    flow += [KeepTogether([heading("Quantitative results"), Paragraph("<b>Class probabilities</b> (softmax outputs "
                           "for this slice, not calibrated risk; confidence band: high from 90%, moderate from 70%, "
                           "otherwise low)", small), Spacer(1, 2),
                           grid(probability_rows(report), (0.4, 0.3, 0.3), header=("Class", "CNN", "ViT (second opinion)")),
                           Spacer(1, 6), Paragraph("<b>AI-marked tumor region (U-Net)</b>", small), Spacer(1, 2),
                           grid(measurement_rows(report), (0.4, 0.6))])]
    impression = Table([[prose(section(narrative.markdown, "Impression"))]], colWidths=[width])
    impression.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), soft), ("BOX", (0, 0), (-1, -1), 0.8, accent),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    flow += [KeepTogether([heading("Impression"), impression]),
             heading("Recommendation"), Paragraph(escape(RECOMMENDATION), body),
             KeepTogether([heading("Input-quality screening"),
                           Paragraph(f"Decision: <b>{escape(report['gate']['decision'])}</b>. "
                                     f"{escape(report['gate']['limitation'])}", small), Spacer(1, 3),
                           grid(screening_rows(report), (0.4, 0.35, 0.25), header=("Check", "Stage", "Result"))]),
             KeepTogether([heading("Models"), grid(model_rows(report), (0.12, 0.3, 0.58),
                                                   header=("Model", "Architecture", "Checkpoint"))]),
             heading("Limitations"), *prose("\n".join(f"- {item}" for item in report["limitations"]))]
    review = Table([[Paragraph("<b>Radiologist review:</b> pending. This report has not been verified or signed.",
                               cell)], [Paragraph(escape(provenance(narrative)), small)]], colWidths=[width])
    review.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, line), ("TOPPADDING", (0, 0), (-1, -1), 5),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    flow += [Spacer(1, 10), KeepTogether([review, Spacer(1, 4),
                                          Paragraph(escape(DISCLAIMER) + f" Image SHA-256 {report['image']['sha256']}.",
                                                    ParagraphStyle("d", parent=small, alignment=TA_RIGHT))])]
    buffer = BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm,
                      bottomMargin=2 * cm, title=f"{TITLE} ({rid})", author="Brain Tumor Classification and Segmentation research software"
                      ).build(flow, onFirstPage=frame, onLaterPages=frame)
    return buffer.getvalue()
