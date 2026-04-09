import io
import os
from typing import Dict, List

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.data import val_transform
from src.model import get_model


LABEL_MAP = {"Alluvial": 0, "Black": 1, "Clay": 2, "Red": 3}
IDX_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model(device: torch.device) -> torch.nn.Module:
    model = get_model(num_classes=4)
    weights_path = os.path.join(os.path.dirname(__file__), "models", "best_model_epoch1.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


app = FastAPI(title="Challenge 1 Soil Classifier", version="1.0.0")

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")
if os.path.isdir(WEB_DIR):
    app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


DEVICE = _get_device()
MODEL = _load_model(DEVICE)


@app.get("/")
def index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=500, detail="Frontend not found. Missing web/index.html")
    return FileResponse(index_path)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, object]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image: {e}")

    x = val_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

    probs_list: List[float] = [float(p) for p in probs.tolist()]
    pred_idx = int(torch.argmax(probs).item())
    pred_label = IDX_TO_LABEL.get(pred_idx, str(pred_idx))
    confidence = probs_list[pred_idx]

    per_class: Dict[str, float] = {IDX_TO_LABEL[i]: probs_list[i] for i in range(4)}

    return {
        "predicted_index": pred_idx,
        "predicted_label": pred_label,
        "confidence": confidence,
        "probabilities": per_class,
        "filename": file.filename,
    }

