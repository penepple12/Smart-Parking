"""
Smart Parking - web demo (Flask + HTML biasa).

Memakai model hasil notebook "Proyek Deep Learning.ipynb":
  - models/best_mobilenet_parking.pth  (MobileNetV2, wajib untuk hasil terbaik)
  - models/best_custom_cnn.pth         (Custom CNN, opsional)

Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
"""

import io
import json
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

from parking_model import CLASS_NAMES, MODEL_SPECS, TRANSFORM

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("PARKING_MODEL_DIR", BASE_DIR / "models"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_SLOTS = 1000


def load_metrics():
    """Hasil evaluasi test set dari train.py (models/metrics.json), jika ada."""
    path = MODEL_DIR / "metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("models", {})
    except (OSError, ValueError):
        return {}


def load_models():
    loaded, errors = {}, {}
    for key, spec in MODEL_SPECS.items():
        path = MODEL_DIR / spec["file"]
        if not path.exists():
            errors[key] = f"File {spec['file']} belum ada di folder models/"
            continue
        try:
            model = spec["build"]()
            state = torch.load(path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state)
            model.to(DEVICE).eval()
            loaded[key] = model
        except Exception as exc:  # file rusak / arsitektur tidak cocok
            errors[key] = f"Gagal memuat {spec['file']}: {exc}"
    return loaded, errors


MODELS, MODEL_ERRORS = load_models()
METRICS = load_metrics()


# ---------------------------------------------------------------------------
# Inferensi
# ---------------------------------------------------------------------------
def parse_slots(raw, img_w, img_h):
    """Ubah JSON [[x, y, w, h], ...] menjadi kotak yang valid di dalam gambar."""
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("Slot harus berupa list [[x, y, w, h], ...]")
    if len(data) > MAX_SLOTS:
        raise ValueError(f"Maksimal {MAX_SLOTS} slot")
    slots = []
    for item in data:
        box = item.get("box") if isinstance(item, dict) else item
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("Setiap slot harus [x, y, w, h]")
        x, y, w, h = (float(v) for v in box)
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(img_w), x + w), min(float(img_h), y + h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError(f"Slot {box} terlalu kecil atau di luar gambar")
        slots.append([x0, y0, x1 - x0, y1 - y0])
    return slots


@torch.no_grad()
def classify_patches(model, patches):
    batch = torch.stack([TRANSFORM(p) for p in patches]).to(DEVICE)
    probs = torch.softmax(model(batch), dim=1).cpu()
    return probs


def predict(model, image, slots):
    whole_image = not slots
    if whole_image:
        slots = [[0, 0, image.width, image.height]]

    patches = [image.crop((x, y, x + w, y + h)) for x, y, w, h in slots]
    probs = []
    for i in range(0, len(patches), 256):
        probs.append(classify_patches(model, patches[i:i + 256]))
    probs = torch.cat(probs)

    results = []
    for box, p in zip(slots, probs):
        idx = int(p.argmax())
        results.append({
            "box": [round(v, 1) for v in box],
            "label": CLASS_NAMES[idx],
            "confidence": round(float(p[idx]), 4),
            "prob_occupied": round(float(p[1]), 4),
        })

    empty = sum(r["label"] == "empty" for r in results)
    return {
        "mode": "whole_image" if whole_image else "slots",
        "image_size": [image.width, image.height],
        "total": len(results),
        "empty": empty,
        "occupied": len(results) - empty,
        "slots": results,
    }


# ---------------------------------------------------------------------------
# Flask
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify({
        "device": str(DEVICE),
        "classes": CLASS_NAMES,
        "models": [
            {"key": k, "label": s["label"], "loaded": k in MODELS,
             "error": MODEL_ERRORS.get(k), "test_metrics": METRICS.get(k)}
            for k, s in MODEL_SPECS.items()
        ],
    })


@app.post("/api/predict")
def api_predict():
    model_key = request.form.get("model", "mobilenet")
    if model_key not in MODEL_SPECS:
        return jsonify(error=f"Model '{model_key}' tidak dikenal"), 400
    if model_key not in MODELS:
        return jsonify(error=MODEL_ERRORS.get(model_key, "Model belum dimuat")), 503

    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Belum ada gambar yang diunggah"), 400
    try:
        image = Image.open(io.BytesIO(file.read()))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="File bukan gambar yang valid"), 400

    try:
        slots = parse_slots(request.form.get("slots"), image.width, image.height)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return jsonify(error=f"Data slot tidak valid: {exc}"), 400

    result = predict(MODELS[model_key], image, slots)
    result["model"] = MODEL_SPECS[model_key]["label"]
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Ukuran file melebihi 20 MB"), 413


if __name__ == "__main__":
    print(f"Device: {DEVICE}")
    for key, spec in MODEL_SPECS.items():
        state = "OK" if key in MODELS else MODEL_ERRORS[key]
        print(f"  {spec['label']}: {state}")
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
