"""
Latih model klasifikasi slot parkir (empty / occupied) dari dataset PKLot (Roboflow, format COCO).

Setiap kotak slot di anotasi dipotong dari fotonya, di-resize ke 64x64, lalu dipakai untuk melatih
MobileNetV2 (transfer learning) dan Custom CNN. Cara potong ini sama dengan cara web memotong slot.

Contoh:
    python train.py                                   # pengaturan default
    python train.py --limit-images 40 --epochs 1      # uji cepat
    python train.py --models mobilenet --epochs 8     # hanya MobileNetV2

Hasil (folder models/):
    best_mobilenet_parking.pth, best_custom_cnn.pth   -> dipakai app.py
    metrics.json                                      -> hasil evaluasi test set
    confusion_<model>.png, curves_<model>.png, errors_<model>.png
"""

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image

from parking_model import CLASS_NAMES, MEAN, MODEL_SPECS, RESIZE, STD, build_mobilenet

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = r"C:\Users\Edwin\Downloads\Proyek Deep Learning"

# Kategori COCO -> index kelas. Kategori lain (mis. "spaces") diabaikan.
CATEGORY_TO_CLASS = {"space-empty": 0, "space-occupied": 1}

LEARNING_RATES = {"mobilenet": 1e-4, "cnn": 1e-3}  # sama dengan notebook


# ---------------------------------------------------------------------------
# 1. Memotong slot dari foto -> cache .npz
# ---------------------------------------------------------------------------
def crop_image(job):
    """Buka satu foto dan potong slot-slotnya. Dipanggil di proses terpisah."""
    path, boxes = job
    with Image.open(path) as im:
        im = im.convert("RGB")
        W, H = im.size
        crops = []
        for x, y, w, h in boxes:
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(W, x + w), min(H, y + h)
            crops.append(np.asarray(RESIZE(im.crop((x0, y0, x1, y1))), dtype=np.uint8))
    return np.stack(crops)


def build_split(data_dir, split, per_image, limit_images, seed, cache_dir, workers):
    cache = cache_dir / f"{split}_p{per_image}_l{limit_images}_s{seed}.npz"
    if cache.exists():
        d = np.load(cache)
        print(f"[{split}] memakai cache {cache.name}: {len(d['y']):,} slot")
        return d["X"], d["y"]

    split_dir = Path(data_dir) / split
    coco = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    cat_to_cls = {c["id"]: CATEGORY_TO_CLASS[c["name"]]
                  for c in coco["categories"] if c["name"] in CATEGORY_TO_CLASS}

    anns = defaultdict(list)
    for a in coco["annotations"]:
        cls = cat_to_cls.get(a["category_id"])
        w, h = a["bbox"][2], a["bbox"][3]
        if cls is not None and w >= 2 and h >= 2:
            anns[a["image_id"]].append((a["bbox"], cls))

    rng = random.Random(seed)
    images = sorted(coco["images"], key=lambda im: im["id"])
    if limit_images:
        images = rng.sample(images, min(limit_images, len(images)))

    jobs, labels = [], []
    for im in images:
        items = anns.get(im["id"], [])
        if per_image and len(items) > per_image:
            items = rng.sample(items, per_image)
        if not items:
            continue
        jobs.append((str(split_dir / im["file_name"]), [b for b, _ in items]))
        labels.append(np.array([c for _, c in items], dtype=np.int64))

    t0 = time.time()
    print(f"[{split}] memotong slot dari {len(jobs):,} foto ...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        X = list(ex.map(crop_image, jobs, chunksize=16))
    X, y = np.concatenate(X), np.concatenate(labels)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, y=y)
    print(f"[{split}] {len(y):,} slot (empty {int((y == 0).sum()):,} / occupied {int((y == 1).sum()):,})"
          f" dalam {time.time() - t0:.0f} detik")
    return X, y


# ---------------------------------------------------------------------------
# 2. Training dan evaluasi
# ---------------------------------------------------------------------------
_MEAN = torch.tensor(MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(STD).view(1, 3, 1, 1)


def to_batch(X, idx, augment, device):
    """uint8 NHWC -> float NCHW ternormalisasi (sama dengan ToTensor + Normalize)."""
    xb = torch.from_numpy(X[idx]).permute(0, 3, 1, 2).float().div_(255)
    if augment:
        flip = torch.rand(len(idx)) < 0.5
        xb[flip] = xb[flip].flip(3)
        xb.mul_(torch.empty(len(idx), 1, 1, 1).uniform_(0.7, 1.3)).clamp_(0, 1)
    return ((xb - _MEAN) / _STD).to(device)


@torch.no_grad()
def predict_probs(model, X, device, batch=512):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        idx = np.arange(i, min(i + batch, len(X)))
        out.append(torch.softmax(model(to_batch(X, idx, False, device)), 1)[:, 1].cpu())
    return torch.cat(out).numpy()


def roc_auc(y, score):
    """ROC-AUC (statistik Mann-Whitney, ties dirata-rata)."""
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / counts)[inv]
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def compute_metrics(y, prob):
    pred = (prob >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": round((tp + tn) / len(y), 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
        "roc_auc": round(roc_auc(y, prob), 5),
        "confusion_matrix": [[tn, fp], [fn, tp]],  # baris = aktual, kolom = prediksi
        "n_test": int(len(y)),
    }


def train_one(key, data, args, device):
    Xtr, ytr, Xva, yva = data
    spec = MODEL_SPECS[key]
    print(f"\n=== {spec['label']} ===")
    model = build_mobilenet(pretrained=True) if key == "mobilenet" else spec["build"]()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATES[key])

    out_path = Path(args.out) / spec["file"]
    best_acc, best_state, history = -1.0, None, []
    steps = math.ceil(len(ytr) / args.batch)
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(len(ytr))
        run_loss = run_correct = seen = 0
        t0 = time.time()
        for s in range(steps):
            idx = np.sort(perm[s * args.batch:(s + 1) * args.batch])
            xb = to_batch(Xtr, idx, True, device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
            if (s + 1) % 100 == 0 or s + 1 == steps:
                rate = seen / (time.time() - t0)
                eta = (len(ytr) - seen) / rate
                print(f"  epoch {epoch}/{args.epochs}  step {s + 1}/{steps}  loss {run_loss / seen:.4f}"
                      f"  acc {run_correct / seen:.4f}  {rate:.0f} img/s  sisa {eta / 60:.1f} menit", flush=True)

        va_prob = predict_probs(model, Xva, device)
        va_pred = (va_prob >= 0.5).astype(np.int64)
        va_acc = float((va_pred == yva).mean())
        eps = 1e-7
        va_loss = float(-np.mean(yva * np.log(va_prob + eps) + (1 - yva) * np.log(1 - va_prob + eps)))
        history.append({"epoch": epoch, "train_loss": run_loss / seen, "train_acc": run_correct / seen,
                        "valid_loss": va_loss, "valid_acc": va_acc})
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, out_path)  # simpan langsung agar aman jika dihentikan
            mark = "  <- terbaik, disimpan"
        print(f"  epoch {epoch}: train acc {run_correct / seen:.4f} | valid loss {va_loss:.4f}"
              f" acc {va_acc:.4f} ({time.time() - t0:.0f} dtk){mark}", flush=True)

    model.load_state_dict(best_state)
    return model, {"best_valid_acc": round(best_acc, 5), "epochs": args.epochs,
                   "learning_rate": LEARNING_RATES[key], "train_time_s": round(time.time() - t_start),
                   "history": history}


# ---------------------------------------------------------------------------
# 3. Gambar untuk laporan
# ---------------------------------------------------------------------------
def save_figures(key, label, metrics, history, Xte, yte, prob, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_xticks([0, 1], CLASS_NAMES); ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix - {label}\nakurasi {metrics['accuracy'] * 100:.2f}%", fontsize=10)
    fig.tight_layout(); fig.savefig(out / f"confusion_{key}.png", dpi=130); plt.close(fig)

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    axes[0].plot(ep, [h["valid_loss"] for h in history], "o-", label="valid")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].plot(ep, [h["train_acc"] for h in history], "o-", label="train")
    axes[1].plot(ep, [h["valid_acc"] for h in history], "o-", label="valid")
    axes[1].set_title("Akurasi"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.suptitle(label); fig.tight_layout(); fig.savefig(out / f"curves_{key}.png", dpi=130); plt.close(fig)

    wrong = np.flatnonzero((prob >= 0.5).astype(np.int64) != yte)
    if len(wrong):
        pick = np.random.default_rng(0).choice(wrong, size=min(16, len(wrong)), replace=False)
        cols = min(8, len(pick)); rows = math.ceil(len(pick) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.7), squeeze=False)
        for a in axes.flat:
            a.axis("off")
        for a, i in zip(axes.flat, pick):
            a.imshow(Xte[i])
            a.set_title(f"A:{CLASS_NAMES[yte[i]][:3]}\nP:{CLASS_NAMES[int(prob[i] >= 0.5)][:3]}",
                        fontsize=7, color="red")
        fig.suptitle(f"Contoh salah prediksi - {label} ({len(wrong):,} dari {len(yte):,})", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"errors_{key}.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA, help="folder dataset (berisi train/valid/test)")
    p.add_argument("--out", default=str(BASE_DIR / "models"), help="folder output model")
    p.add_argument("--cache", default=str(BASE_DIR / "cache"), help="folder cache potongan slot")
    p.add_argument("--models", default="mobilenet,cnn", help="model yang dilatih, pisahkan dengan koma")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--train-per-image", type=int, default=8, help="slot diambil per foto (0 = semua)")
    p.add_argument("--valid-per-image", type=int, default=6)
    p.add_argument("--test-per-image", type=int, default=0)
    p.add_argument("--limit-images", type=int, default=0, help="batasi jumlah foto per split (uji cepat)")
    p.add_argument("--threads", type=int, default=0, help="thread CPU untuk torch (0 = otomatis)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    for k in keys:
        if k not in MODEL_SPECS:
            p.error(f"model tidak dikenal: {k} (pilihan: {', '.join(MODEL_SPECS)})")

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = max(1, (os.cpu_count() or 2) - 2)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache)
    print(f"Device: {device} | torch threads: {torch.get_num_threads()} | dataset: {args.data}")

    Xtr, ytr = build_split(args.data, "train", args.train_per_image, args.limit_images, args.seed, cache_dir, workers)
    Xva, yva = build_split(args.data, "valid", args.valid_per_image, args.limit_images, args.seed, cache_dir, workers)
    Xte, yte = build_split(args.data, "test", args.test_per_image, args.limit_images, args.seed, cache_dir, workers)

    metrics_path = out / "metrics.json"
    try:
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {"models": {}}
    report.update({
        "updated": datetime.now().isoformat(timespec="seconds"),
        "dataset": "PKLot (Roboflow, 640x640, COCO)",
        "samples": {"train": int(len(ytr)), "valid": int(len(yva)), "test": int(len(yte))},
        "settings": {k: v for k, v in vars(args).items() if k not in ("out", "cache")},
    })

    for key in keys:
        label = MODEL_SPECS[key]["label"]
        model, info = train_one(key, (Xtr, ytr, Xva, yva), args, device)
        t0 = time.time()
        prob = predict_probs(model, Xte, device)
        m = compute_metrics(yte, prob)
        m.update(info)
        m["test_time_s"] = round(time.time() - t0)
        report["models"][key] = m
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        save_figures(key, label, m, info["history"], Xte, yte, prob, out)
        print(f"\n[{label}] TEST ({len(yte):,} slot): accuracy {m['accuracy']:.4f}  precision {m['precision']:.4f}"
              f"  recall {m['recall']:.4f}  F1 {m['f1']:.4f}  ROC-AUC {m['roc_auc']:.4f}")
        print(f"  confusion matrix [[TN, FP], [FN, TP]] = {m['confusion_matrix']}")

    print(f"\nSelesai. Model dan grafik tersimpan di {out}")


if __name__ == "__main__":
    main()
