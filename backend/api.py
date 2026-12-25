import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .models import MODEL_REPO, load_models
from .pipeline import process_image

logger = logging.getLogger(__name__)
inference_lock = Lock()
Method = Literal["VGG19", "TROCR"]


@asynccontextmanager
async def lifespan(app):
    app.state.models = load_models()
    yield
    del app.state.models


app = FastAPI(title="License Plate Detection API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://{host}:{port}"
        for host in ("localhost", "127.0.0.1")
        for port in (5173, 4173)
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


if os.environ.get("ANPR_SERVE_WEB") == "1":
    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    app.mount("/web", StaticFiles(directory=dist, html=True), name="web")


@app.get("/health")
def health():
    models = app.state.models
    return {
        "status": "healthy",
        "device": models.device,
        "model_repo": MODEL_REPO,
        "detection_model_loaded": models.detector is not None,
        "vgg19_loaded": models.classifier is not None,
        "trocr_loaded": models.trocr is not None,
    }


@app.get("/")
def root():
    return {**health(), "status": "ok", "message": app.title, "model": MODEL_REPO}


def detect(file, confidence, ocr_method):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "File must be an image")
    if file.size and file.size > 15 * 1024 * 1024:
        raise HTTPException(413, "Maximum file size is 15 MiB")
    try:
        with Image.open(file.file) as src:
            if src.width * src.height > 24000000:
                raise HTTPException(413, "Maximum image size is 24 megapixels")
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid image data") from exc
    try:
        with inference_lock:
            return process_image(image, app.state.models, confidence, ocr_method)
    except Exception as exc:
        logger.exception("Image inference failed")
        raise HTTPException(500, "Image inference failed") from exc


@app.post("/detect")
def single(
    file: UploadFile,
    confidence: float = Query(0.25, ge=0, le=1),
    ocr_method: Method = "VGG19",
):
    return detect(file, confidence, ocr_method)


@app.post("/detect/batch")
def batch(
    files: list[UploadFile],
    confidence: float = Query(0.25, ge=0, le=1),
    ocr_method: Method = "VGG19",
):
    if len(files) > 10:
        raise HTTPException(400, "Maximum 10 images per batch")
    results = []
    for file in files:
        try:
            result = detect(file, confidence, ocr_method)
        except HTTPException as exc:
            result = {"success": False, "error": exc.detail}
        results.append({**result, "filename": file.filename})
    return {"success": True, "total_images": len(files), "results": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
