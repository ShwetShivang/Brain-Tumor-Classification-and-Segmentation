"""Streamlit fallback for Brain Tumor Classification and Segmentation. Uses the same gated pipeline as the API."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.demo_samples import rejection_samples, sample_paths
import src.pipeline as pipeline
from src.report.llm_report import render_text

st.set_page_config(page_title="Brain Tumor Classification and Segmentation", page_icon="◉", layout="wide")
st.markdown("""
<style>
.stApp {background:#101c26;color:#e4edf0;color-scheme:dark}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:1140px;padding-top:3rem}
h1,h2,h3 {color:#edf5f6;letter-spacing:-.035em}
[data-testid="stMainBlockContainer"] {border-top:4px solid #53ccbd}
[data-testid="stVerticalBlockBorderWrapper"] {background:#182a36;border-radius:16px}
</style>""", unsafe_allow_html=True)
LABELS = {"notumor": "No tumor", "glioma": "Glioma", "pituitary": "Pituitary", "meningioma": "Meningioma"}


def blend_heatmap(image, heat):
    color = cv2.cvtColor(cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    alpha = heat[..., None] * 0.55
    return np.uint8(image * (1 - alpha) + color * alpha)


def blend_mask(image, mask):
    out = image.copy()
    region = mask.astype(bool)
    out[region] = image[region] * 0.6 + np.array([255, 59, 107]) * 0.4
    outline = mask.astype(np.uint8) - cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    out[outline.astype(bool)] = [255, 59, 107]
    return out


def show_checks(gate):
    rows = [{"Stage": c["stage"], "Check": c["name"], "Result": c["status"].upper(),
             "Value": None if c["value"] is None else round(c["value"], 4),
             "Threshold": None if c["threshold"] is None else round(c["threshold"], 4),
             "Detail": c["detail"]} for c in gate["checks"]]
    st.dataframe(rows, hide_index=True, use_container_width=True)


st.title("MRI Studio")
st.caption("Brain MRI classification  /  EfficientNet-B0  /  Research use only")
source = st.radio("Image source", ["Dataset sample", "Upload image"], horizontal=True)
data = None
if source == "Dataset sample":
    directory = ROOT / "data/raw/nickparvar/Testing"
    samples = list(sample_paths(directory))
    if samples:
        originals = {f"{p.parent.name}/{p.name}": p for p in samples}
        altered = rejection_samples(samples[0].read_bytes())
        runtime = pipeline.get_runtime()
        fixtures = {f"Benchmark fixture / {f['attack']} eps {f['epsilon']}/255 / {f['label']} / "
                    f"{Path(f['path']).name}": ROOT / f["path"]
                    for f in sorted(runtime.fixtures.values(), key=lambda f: f["path"])
                    if f["kind"] == "adversarial" and (ROOT / f["path"]).is_file()}
        fixtures = dict(list({k.split(" / ")[1]: (k, v) for k, v in fixtures.items()}.values()))
        choice = st.selectbox("Select a test slice, a rejection demo or a labeled benchmark fixture",
                              [*originals, *altered, *fixtures])
        if choice in altered:
            data = altered[choice]
            st.caption("This sample was intentionally altered to demonstrate the input checks.")
        elif choice in fixtures:
            data = fixtures[choice].read_bytes()
            st.caption("Precomputed adversarial benchmark fixture with documented provenance.")
        else:
            data = originals[choice].read_bytes()
    else:
        st.info("Choose Upload image to analyze your own MRI slice.")
else:
    upload = st.file_uploader("Choose one MRI slice · JPEG or PNG · up to 10 MiB", type=["jpg", "jpeg", "png"])
    if upload:
        data = upload.getvalue()

if data is None:
    st.session_state.pop("analysis", None)
    st.stop()

key = hashlib.sha256(data).hexdigest()
if st.session_state.get("analysis_key") != key:
    # A new image always clears the previous prediction, overlays and downloads.
    st.session_state.pop("analysis", None)
    st.session_state.analysis_key = key
    try:
        st.session_state.analysis = pipeline.analyze(data, source="Streamlit fallback")
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        st.session_state.pop("analysis_key", None)
        st.error(f"Screening unavailable. {exc}")
        st.stop()
analysis = st.session_state.analysis
gate = analysis.gate

if not analysis.released:
    st.error(gate["title"])
    st.write(gate["message"] or "The screen did not pass.")
    if gate["decision"] == pipeline.ADVERSARIAL_SUSPECTED:
        st.caption(gate["limitation"])
    show_checks(gate)
    st.caption("No classification, Grad-CAM, segmentation or report was generated. Choose another image.")
    st.stop()

report = analysis.report
image = analysis.image
left, right = st.columns([1.12, 1], gap="large")
with left.container(border=True):
    st.subheader("Slice viewer")
    st.image(image, use_container_width=True)
    if analysis.heatmap is not None:
        st.image(blend_heatmap(image, analysis.heatmap), caption="Predicted-class Grad-CAM", use_container_width=True)
        st.caption(report["explanations"]["grad_cam"]["description"])
    if analysis.mask is not None:
        st.image(blend_mask(image, analysis.mask), caption="Tumor region (U-Net)", use_container_width=True)
        st.caption(report["explanations"]["segmentation"]["domain_note"])
    else:
        st.caption(f"U-Net overlay not shown: {report['explanations']['segmentation']['reason']}")
    st.caption(f"{report['image']['identifier']}  ·  {report['image']['width']} × {report['image']['height']} px")
with right.container(border=True):
    st.success("Stage 1 robustness screen passed · " + " · ".join(
        f"{name.replace('_', ' ')} {value:.2f}" for name, value in gate["signals"].items()))
    with st.expander("Checks performed"):
        show_checks(gate)
    st.subheader("Classification")
    st.metric("Highest-scoring class", LABELS[report["classification"]["predicted_class"]])
    for label, score in sorted(analysis.scores.items(), key=lambda item: -item[1]):
        st.progress(score, text=f"{LABELS[label]}  ·  {score:.2%}")
    st.caption("Scores describe the classifier output for this slice.")
    if analysis.vit_scores is None:
        st.caption(f"ViT unavailable: {gate['components']['vit']['reason']}")
    st.caption("Dice and IoU unavailable: no matched reference mask.")
    st.divider()
    st.subheader("Export summary")
    a, b = st.columns(2)
    stem = report["image"]["identifier"]
    a.download_button("Text report", render_text(report), f"brain-tumor-{stem}.txt", "text/plain")
    b.download_button("JSON data", json.dumps(report, indent=2), f"brain-tumor-{stem}.json", "application/json")
    if st.button("Write detailed report (local LLM)"):
        from src.report import narrative as nar
        with st.spinner("The local model is writing the report (about a minute)..."):
            try:
                result = nar.generate(report, pipeline.get_runtime().config.get("report_llm"))
                st.session_state.narrative = (key, nar.document(report, result), result.status,
                                              nar.to_pdf(report, result, {"scan": analysis.image, "mask": analysis.mask}))
            except RuntimeError as exc:
                st.error(str(exc))
    if st.session_state.get("narrative", (None,))[0] == key:
        _, document, status, pdf = st.session_state.narrative
        st.caption("Every number was checked against the measured results." if status == "verified" else
                   "The LLM draft failed the number check; the template report is shown instead.")
        c, d = st.columns(2)
        c.download_button("Detailed report (PDF)", pdf, f"brain-tumor-{stem}-detailed.pdf", "application/pdf")
        d.download_button("Detailed report (Markdown)", document, f"brain-tumor-{stem}-detailed.md", "text/markdown")
        with st.expander("Read the detailed report"):
            st.markdown(document)
