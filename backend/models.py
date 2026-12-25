import os
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

MODEL_REPO = "ranm26/rtdetr-v2-setup8"
VGG19_REPO = "ranm26/my-vgg19-classifier-v3"


@dataclass
class Models:
    detector: Any
    processor: Any
    classifier: Any
    device: str
    trocr: tuple | None = None


def load_models():
    import keras
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoImageProcessor,
        DetrImageProcessor,
        RTDetrV2ForObjectDetection,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_REPO)
    except (OSError, ValueError):
        processor = DetrImageProcessor.from_pretrained(MODEL_REPO)
    detector = RTDetrV2ForObjectDetection.from_pretrained(MODEL_REPO).to(device).eval()
    path = hf_hub_download(repo_id=VGG19_REPO, filename="vgg19_v4_final.keras")
    return Models(
        detector, processor, keras.models.load_model(path, compile=False), device
    )
