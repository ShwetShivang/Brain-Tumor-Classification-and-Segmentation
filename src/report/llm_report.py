"""Structured research report for one screened MRI slice.

Reports are produced only by ``src.pipeline.analyze`` after the upload gate
passes. They describe the actual run: U-Net tumor-region measurements are given in
pixels and image coordinates only; no clinical diagnoses or treatment recommendations.
"""
import argparse
import json
from pathlib import Path

from src.inference import CLASSES, MAX_BYTES

SCHEMA = "neurolens.research-report/2.0"
LIMITATIONS = [
    "Research use only. This is not a clinical diagnosis and must not guide treatment.",
    "Class probabilities are the CNN's softmax outputs for one 2D slice; they are not calibrated risk estimates.",
    "Grad-CAM shows model attribution, not tumor location or extent; measured against expert masks it rarely points at the tumor.",
    "The U-Net tumor region is a research segmentation (Dice 0.77 on unseen patients), not a clinical measurement.",
    "The upload screen is reference-free: passing it does not prove the image is unmodified, and failing it "
    "does not prove an attack.",
    "JPEG/PNG uploads carry no pixel spacing, patient orientation or sequence information: tumor-region sizes are "
    "in pixels and positions are in image coordinates, not physical or anatomical units.",
]
ORIENTATION_NOTE = ("Positions are in image coordinates (as displayed). The upload stores no patient orientation, "
                    "so image-left is not necessarily patient-left.")
SIZE_NOTE = "Physical size unavailable: the upload carries no pixel spacing."


def _thirds(value, names):
    return names[min(2, int(3 * value))]


def position(cx, cy):
    """Image-coordinate position from the centroid (fractions of width/height), e.g. 'upper-right part of the image'."""
    parts = [p for p in (_thirds(cy, ["upper", "", "lower"]), _thirds(cx, ["left", "", "right"])) if p]
    return ("-".join(parts) if parts else "central") + " part of the image"


def head_area(gray):
    """Pixels of the head cross-section: Otsu foreground, largest component, holes filled."""
    import cv2
    import numpy as np
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, fg = cv2.threshold(blur, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(fg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    filled = np.zeros_like(gray, np.uint8)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    return int(filled.sum())


def tumor_findings(mask, image=None):
    """Measurements of the U-Net tumor region, in pixels and image coordinates."""
    import cv2
    import numpy as np
    m = np.asarray(mask) > 0
    h, w = m.shape
    if not m.any():
        return {"detected": False}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = max(4, int(0.0002 * h * w))  # specks under 0.02% of the image are not measured
    keep = 1 + np.flatnonzero(areas >= min_area)
    if not len(keep):
        keep = [1 + int(np.argmax(areas))]
    regions = len(keep)
    m = np.isin(labels, keep)
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean() / w, ys.mean() / h
    area = int(m.sum())
    out = {"detected": True, "regions": regions, "area_px": area,
           "area_percent_of_image": round(100 * area / (h * w), 2),
           "area_percent_of_head": None,
           "bounding_box_px": {"width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1)},
           "centroid_percent": {"x": round(float(100 * cx), 1), "y": round(float(100 * cy), 1)},
           "position": position(cx, cy),
           "orientation_note": ORIENTATION_NOTE, "physical_size": SIZE_NOTE}
    if image is not None:
        gray = image if image.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
        head = head_area(gray)
        if head >= 0.1 * h * w:  # a plausible head outline was found
            out["area_percent_of_head"] = round(100 * min(area, head) / head, 2)
    return out


def build_report(*, image, sha256, scores, gate, components, preprocessing, source, grad_cam,
                 segmentation, device, timestamp, vit_scores=None):
    scores = [float(x) for x in scores]
    predicted = CLASSES[max(range(len(scores)), key=scores.__getitem__)]
    return {
        "schema": SCHEMA,
        "purpose": "Research classification only",
        "run": {"timestamp_utc": timestamp, "entry_point": source, "device": device,
                "latency_ms": gate["timings_ms"]},
        "image": {"identifier": "img-" + sha256[:12], "sha256": sha256,
                  "width": int(image.shape[1]), "height": int(image.shape[0]),
                  "channels": int(image.shape[2]), "original_filename": "omitted for anonymity"},
        "models": components,
        "preprocessing": preprocessing,
        "gate": {"decision": gate["decision"], "checks": gate["checks"], "thresholds": gate["thresholds"],
                 "threshold_provenance": gate["threshold_provenance"],
                 "signals": gate["signals"], "cnn_vit_l1": gate["consensus_l1"],
                 "limitation": gate["limitation"]},
        "classification": {"model": "cnn", "predicted_class": predicted,
                           "probabilities": dict(zip(CLASSES, scores)),
                           "second_opinion": None if vit_scores is None else {
                               "model": "vit", "predicted_class": CLASSES[max(range(len(vit_scores)), key=list(vit_scores).__getitem__)],
                               "probabilities": dict(zip(CLASSES, map(float, vit_scores)))}},
        "explanations": {"grad_cam": grad_cam, "segmentation": segmentation},
        "limitations": LIMITATIONS,
    }


def _fmt(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_text(report):
    img, cls, gate, run = report["image"], report["classification"], report["gate"], report["run"]
    out = ["Brain Tumor Classification and Segmentation: research inference report", "=" * 70, report["purpose"], "",
           "RUN", f"  Timestamp (UTC): {run['timestamp_utc']}", f"  Entry point:     {run['entry_point']}",
           f"  Device:          {run['device']}", "",
           "IMAGE", f"  Identifier:      {img['identifier']}", f"  SHA-256:         {img['sha256']}",
           f"  Dimensions:      {img['width']} x {img['height']} px, {img['channels']} channels",
           "  Filename:        omitted for anonymity", "",
           "MODELS AND CHECKPOINTS"]
    for name, info in report["models"].items():
        if info["available"]:
            extra = ", ".join(f"{k} {v}" for k, v in info.items()
                              if k in ("epoch", "best_val_f1") and v is not None)
            out.append(f"  {name.upper():5} {info['architecture']} - {info['checkpoint']}"
                       + (f" ({extra})" if extra else ""))
            out.append(f"        sha256 {info['sha256']}")
        else:
            out.append(f"  {name.upper():5} unavailable - {info['reason']}")
    out += ["", "PREPROCESSING"] + [f"  {k}: {v}" for k, v in report["preprocessing"].items()]
    out += ["", "UPLOAD GATE", f"  Decision: {gate['decision']}",
            "  Thresholds: " + ", ".join(f"{k} {v}" for k, v in gate["thresholds"].items()),
            f"  Threshold provenance: {gate['threshold_provenance']}", "  Checks performed:"]
    for check in gate["checks"]:
        value = "" if check["value"] is None else f" [value {_fmt(check['value'], 3)}" + (
            "" if check["threshold"] is None else f", threshold {_fmt(check['threshold'], 3)}") + "]"
        out.append(f"    - {check['stage']}/{check['name']}: {check['status'].upper()}{value}")
        out.append(f"      {check['detail']}")
    out += [f"  Note: {gate['limitation']}", "",
            "CLASSIFICATION (CNN softmax, four classes)",
            f"  Highest-scoring class: {cls['predicted_class']}"]
    out += [f"    {name:<11} {score:8.4%}" for name, score in cls["probabilities"].items()]
    cam, seg = report["explanations"]["grad_cam"], report["explanations"]["segmentation"]
    out += ["", "EXPLANATIONS",
            f"  Grad-CAM: {'available' if cam['available'] else 'not available'} "
            f"(target class {cam['target_class']}, layer {cam['layer']})", f"    {cam['description']}",
            f"  U-Net segmentation: {'available' if seg['available'] else 'unavailable - ' + str(seg['reason'])}"]
    if seg.get("domain_note"):
        out.append(f"    {seg['domain_note']}")
    found = seg.get("findings")
    if found and found["detected"]:
        box = found["bounding_box_px"]
        out += [f"    Tumor region: {found['regions']} region(s), {found['area_px']} px "
                f"({found['area_percent_of_image']}% of the image"
                + (f", {found['area_percent_of_head']}% of the head area" if found.get("area_percent_of_head") else "")
                + f"), extent {box['width']} x {box['height']} px", f"    Position: {found['position']}",
                f"    {found['orientation_note']} {found['physical_size']}"]
    elif found:
        out.append("    Tumor region: none marked")
    if seg["dice"] is not None:
        out.append(f"    Dice {seg['dice']:.4f}, IoU {seg['iou']:.4f} against the supplied reference mask")
    else:
        out.append("    Dice / IoU: not computed (no matched reference mask)")
    out += ["", "LIMITATIONS"] + [f"  - {item}" for item in report["limitations"]]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-path", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("results/phase7"), type=Path)
    parser.add_argument("--narrative", action="store_true",
                        help="Also write a detailed report (.md and .pdf) with the local LLM (configs/base.yaml report_llm).")
    args = parser.parse_args()
    from src.pipeline import analyze
    try:
        with args.image_path.open("rb") as stream:
            analysis = analyze(stream.read(MAX_BYTES + 1), source="report CLI")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Report unavailable: {exc}\n")
    if not analysis.released:
        gate = analysis.gate
        parser.exit(2, f"{gate['title']}: {gate['message'] or 'see checks'}\nNo report was generated.\n")
    report = analysis.report
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = report["image"]["identifier"] + "_report"
    (args.output_dir / (stem + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output_dir / (stem + ".txt")).write_text(render_text(report), encoding="utf-8")
    print(args.output_dir / (stem + ".txt"))
    if args.narrative:
        from src.pipeline import get_runtime
        from src.report import narrative as nar
        result = nar.generate(report, get_runtime().config.get("report_llm"))
        markdown = nar.document(report, result)
        (args.output_dir / (stem + "_detailed.md")).write_text(markdown, encoding="utf-8")
        images = {"scan": analysis.image, "mask": analysis.mask}
        (args.output_dir / (stem + "_detailed.pdf")).write_bytes(nar.to_pdf(report, result, images))
        print(args.output_dir / (stem + "_detailed.pdf"), f"({result.status}, {result.seconds:.0f} s)")


if __name__ == "__main__":
    main()
