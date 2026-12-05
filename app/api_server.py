"""Local API for Brain Tumor Classification and Segmentation: research inference and sensitivity demonstrations."""
import base64
import json
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matplotlib import colormaps
from PIL import Image
from starlette.concurrency import run_in_threadpool

from app.demo_samples import sample_paths
from src.inference import CLASSES, MAX_BYTES
from src.pipeline import HTTP_STATUS, analyze, get_runtime, screen
from src.report.llm_report import render_text

ROOT = Path(__file__).resolve().parents[1]
TESTING = ROOT / "data/raw/nickparvar/Testing"


@asynccontextmanager
async def lifespan(_app):
    get_runtime()  # load checkpoints once at startup
    yield


app = FastAPI(title="Brain Tumor Classification and Segmentation", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[
    "http://localhost:5173", "http://127.0.0.1:5173",
], allow_methods=["GET", "POST"])


def runtime():
    return get_runtime()


def encode(image):
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def encode_heatmap(heat):
    if heat is None:
        return None
    rgba = colormaps["turbo"](heat, bytes=True)
    rgba[..., 3] = np.uint8(255 * heat)
    return encode(rgba)


def encode_contour(mask):
    if mask is None:
        return None
    from src.report.overlay import tumor_overlay
    return encode(tumor_overlay(mask))


def blocked(gate):
    """Raise the gate outcome. No classification, overlay or report is attached."""
    raise HTTPException(HTTP_STATUS[gate["decision"]], {
        "outcome": gate["decision"], "message": gate["message"] or gate["title"], "gate": gate})


def predict(data, name, source="Dashboard upload"):
    analysis = analyze(data, source=source, runtime=runtime())
    if not analysis.released:
        blocked(analysis.gate)
    report = analysis.report
    return {"report": report, "text": render_text(report), "display_name": Path(name).name,
            "preview": encode(analysis.image), "overlay": encode_heatmap(analysis.heatmap),
            "segmentation": encode_contour(analysis.mask), "dice": report["explanations"]["segmentation"]["dice"],
            "iou": report["explanations"]["segmentation"]["iou"], "vit_scores": analysis.vit_scores,
            "gate": analysis.gate, "attention": analysis.attention}


@app.get("/api/status")
def status():
    rt = runtime()
    components = rt.components()
    return {"cnn": components["cnn"]["available"], "vit": components["vit"]["available"],
            "unet": components["unet"]["available"], "components": components,
            "thresholds": rt.guard.thresholds, "threshold_provenance": rt.threshold_provenance,
            "benchmark_fixtures": len(rt.fixtures), "cuda": torch.cuda.is_available()}


@app.get("/api/samples")
def samples():
    return [{"label": path.parent.name, "name": path.name} for path in sample_paths(TESTING)]


@app.get("/api/samples/{label}/{filename}")
def sample_image(label: str, filename: str):
    if {"label": label, "name": filename} not in samples():
        raise HTTPException(404, "Sample unavailable.")
    return FileResponse(TESTING / label / filename)


@app.post("/api/sample/{label}/{filename}")
def sample(label: str, filename: str):
    if {"label": label, "name": filename} not in samples():
        raise HTTPException(404, "Sample unavailable.")
    return predict((TESTING / label / filename).read_bytes(), filename, "Dashboard dataset sample")


def benchmark_samples():
    """A few labeled benchmark fixtures with documented provenance, one per attack setting."""
    rt, seen, items = runtime(), set(), []
    for sha, item in sorted(rt.fixtures.items(), key=lambda kv: kv[1]["path"]):
        key = (item["kind"], item.get("attack"), item.get("epsilon"))
        if key in seen or not (ROOT / item["path"]).is_file():
            continue
        seen.add(key)
        items.append({"id": sha[:16], "kind": item["kind"], "label": item["label"], "attack": item.get("attack"),
                      "epsilon": item.get("epsilon"), "name": Path(item["path"]).name, "path": item["path"]})
    return items


def fixture(fixture_id):
    match = next((item for item in benchmark_samples() if item["id"] == fixture_id), None)
    if match is None:
        raise HTTPException(404, "Benchmark fixture unavailable.")
    return match


@app.get("/api/benchmark-samples")
def list_benchmark_samples():
    return [{k: v for k, v in item.items() if k != "path"} for item in benchmark_samples()]


@app.get("/api/benchmark/{fixture_id}")
def benchmark_image(fixture_id: str):
    return FileResponse(ROOT / fixture(fixture_id)["path"])


@app.post("/api/benchmark/{fixture_id}")
def benchmark_sample(fixture_id: str):
    item = fixture(fixture_id)
    return predict((ROOT / item["path"]).read_bytes(), item["name"], "Dashboard benchmark fixture")


async def image_body(request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose an image up to 10 MiB.")
        data.extend(chunk)
    return bytes(data)


@app.post("/api/predict")
async def upload(request: Request, name: str = "upload"):
    return await run_in_threadpool(predict, await image_body(request), name)


def preview(data, budget):
    rt = runtime()
    with rt.lock:
        inspection, gate = screen(data, rt)
        if not inspection.passed or gate["decision"] != inspection.status:
            blocked(gate)
        image = inspection.image
        changed = np.minimum(image.astype(np.int16) + budget, 255).astype(np.uint8)
        delta = np.uint8(np.minimum((changed.astype(np.int16) - image) * 10, 255))
        vit = rt.vit_probabilities if rt.vit.available else None

        def compare(scores):
            before, after = np.asarray(scores(image)), np.asarray(scores(changed))
            return {"clean": dict(zip(CLASSES, before.tolist())), "changed": dict(zip(CLASSES, after.tolist())),
                    "l1": float(np.abs(before - after).sum())}

        return {"clean": encode(image), "changed": encode(changed), "amplified": encode(delta),
                "cnn": compare(rt.classifier.scores), "vit": compare(vit) if vit else None}


@app.post("/api/robustness-preview")
async def robustness(request: Request, pixel_budget: int = Query(0, ge=0, le=8)):
    return await run_in_threadpool(preview, await image_body(request), pixel_budget)


async def json_body(request, limit=512 * 1024):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "Report too large.")
        data.extend(chunk)
    try:
        return json.loads(bytes(data))
    except ValueError as exc:
        raise HTTPException(422, "Send the report JSON returned by /api/predict.") from exc


def narrative(body):
    """Body: a report from /api/predict, or {"report": ..., "images": {"scan": data URL, "tumor": data URL}}."""
    from src.report import narrative as nar
    report, images = (body.get("report"), body.get("images")) if isinstance(body, dict) and "report" in body else (body, None)
    try:
        result = nar.generate(report, runtime().config.get("report_llm"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    markdown = nar.document(report, result)
    try:
        pdf = "data:application/pdf;base64," + base64.b64encode(nar.to_pdf(report, result, images)).decode("ascii")
    except ImportError:  # reportlab not installed: Markdown only
        pdf = None
    return {**result.as_dict(), "document": markdown, "pdf": pdf}


@app.post("/api/narrative")
async def detailed_report(request: Request):
    """Detailed report from the local LLM for a report returned by /api/predict (numbers verified)."""
    return await run_in_threadpool(narrative, await json_body(request, limit=12 * 1024 * 1024))


@app.get("/api/gate-evaluation")
def gate_evaluation():
    path = ROOT / "results/robustness/gate_evaluation.json"
    if not path.is_file():
        raise HTTPException(404, "No measured gate evaluation yet. Run python -m src.eval.evaluate_gate.")
    return FileResponse(path, media_type="application/json")


@app.get("/api/config/{name}")
def config(name: str):
    if name not in {"base.yaml", "cnn_classifier.yaml", "vit_classifier.yaml"}:
        raise HTTPException(404, "Unknown config.")
    return FileResponse(ROOT / "configs" / name, media_type="text/plain")


GENERATORS = {"DDPM": "diffusion", "DCGAN": "gan", "Conv-VAE": "vae"}


@app.get("/api/generative/{model}")
def generations(model: str):
    if model not in GENERATORS:
        raise HTTPException(404, "Unknown model.")
    paths = sorted((ROOT / "results/phase5" / GENERATORS[model]).glob("*.png"))
    return [p.name for p in paths]


@app.get("/api/generative/{model}/{name}")
def generation(model: str, name: str):
    if name not in generations(model):
        raise HTTPException(404, "Artifact unavailable.")
    return FileResponse(ROOT / "results/phase5" / GENERATORS[model] / name)


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="workstation")
