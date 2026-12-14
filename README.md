# Smart Parking - Web Demo

Web sederhana (Flask + HTML/CSS/JS biasa) untuk mendeteksi slot parkir **kosong** atau **terisi**
memakai model dari notebook *Proyek Deep Learning.ipynb* (MobileNetV2 dan Custom CNN).

## Struktur folder

```
smart-parking-web/
├── app.py               # server Flask + pemuatan model + endpoint prediksi
├── parking_model.py     # arsitektur model + preprocessing (dipakai app.py dan train.py)
├── train.py             # skrip training dari dataset PKLot
├── requirements.txt
├── models/              # file .pth hasil training + metrics.json + grafik
├── cache/               # potongan slot hasil train.py (boleh dihapus)
├── templates/index.html # halaman web
└── static/              # style.css, app.js, dan sample/ (foto contoh PKLot)
```

## 1. Latih model (`train.py`)

Dataset: [PKLot di Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset)
(ekspor Roboflow, foto 640×640, anotasi COCO dengan kategori `space-empty` dan `space-occupied`).
Ekstrak sehingga ada folder `train/`, `valid/`, `test/` yang masing-masing berisi `_annotations.coco.json`.

```powershell
.\.venv\Scripts\python.exe train.py --data "C:\Users\Edwin\Downloads\Proyek Deep Learning"
```

Yang dilakukan skrip:
1. Memotong setiap kotak slot dari foto, lalu resize ke 64×64 (hasilnya disimpan di `cache/` supaya run berikutnya cepat).
   Default: 8 slot acak per foto untuk train, 6 untuk valid, dan **semua** slot untuk test.
2. Melatih MobileNetV2 (pretrained ImageNet, lr 1e-4) dan Custom CNN (lr 1e-3), masing-masing 5 epoch,
   dengan augmentasi flip horizontal dan kecerahan. Model terbaik dipilih berdasarkan akurasi valid.
3. Mengevaluasi di test set dan menyimpan hasilnya ke `models/`:

| File | Isi |
|---|---|
| `best_mobilenet_parking.pth`, `best_custom_cnn.pth` | bobot model, dipakai web |
| `metrics.json` | accuracy, precision, recall, F1, ROC-AUC, confusion matrix, riwayat per epoch |
| `confusion_*.png`, `curves_*.png`, `errors_*.png` | grafik untuk laporan |

Opsi berguna: `--epochs 8`, `--models mobilenet`, `--train-per-image 0` (semua slot, jauh lebih lama),
`--limit-images 40 --epochs 1` (uji cepat). Lihat `python train.py --help`.

Di laptop tanpa GPU NVIDIA (Ryzen 7 7730U), training default memakan waktu sekitar 35 menit.
Folder `cache/` (sekitar 1,8 GB) boleh dihapus setelah training. Konsekuensinya, run berikutnya akan memotong ulang slot (sekitar 1 menit).

### Hasil training (test set, 70.684 slot, 5 epoch)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Waktu training |
|---|---|---|---|---|---|---|
| MobileNetV2 (transfer learning) | **97,87%** | 96,68% | 99,00% | **0,978** | **0,996** | 22 menit |
| Custom CNN (baseline) | 97,30% | 94,92% | 99,75% | 0,973 | 0,993 | 12 menit |

Kelas positif = *occupied*. Train: 68.016 slot (8 per foto), valid: 14.544 slot (6 per foto).
Kedua model jarang melewatkan mobil (recall tinggi), tapi Custom CNN lebih sering mengira slot kosong sebagai terisi
(1.820 false positive, dibanding 1.161 pada MobileNetV2). Detail lengkap ada di `models/metrics.json`.

> Catatan untuk laporan: Roboflow membagi train/valid/test secara acak per foto, sehingga foto dari kamera dan hari
> yang sama bisa muncul di train dan test. Akurasi test yang sangat tinggi wajar untuk PKLot, tapi bisa lebih rendah
> pada kamera atau parkiran yang belum pernah dilihat model.

## 2. Jalankan

Virtual environment `.venv` di folder ini sudah berisi semua library, jadi cukup:

```powershell
cd C:\Users\Edwin\Project\smart-parking-web
.\.venv\Scripts\python.exe app.py
```

Di komputer lain (instal dari awal):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

Buka **http://127.0.0.1:5000** di browser.

## 3. Cara pakai

1. **Unggah foto** parkiran (klik atau seret file), atau klik **Coba foto contoh (PKLot)** untuk memuat satu foto test set lengkap dengan 100 slot dan labelnya.
2. **Pilih model** (MobileNetV2 atau Custom CNN).
3. **Tentukan slot parkir**, salah satu cara:
   - **Gambar manual**: seret mouse di atas foto untuk membuat kotak tiap slot. Klik kanan pada kotak untuk menghapus.
   - **Dari anotasi COCO**: klik *Ambil slot dari anotasi COCO* dan pilih `_annotations.coco.json` dari folder dataset
     (`train/`, `valid/`, atau `test/`). Foto yang diunggah harus berasal dari folder yang sama, dengan nama file yang sama.
     Kalau nama kategori anotasi mengandung *empty*/*occupied*, web juga menampilkan berapa prediksi yang cocok dengan label aslinya.
   - **Tanpa slot**: seluruh foto diklasifikasi sebagai satu slot.
   - Kotak yang sudah digambar bisa disimpan (*Simpan slot* → `slots.json`) dan dimuat lagi untuk foto lain dari kamera yang sama.
4. Klik **Analisis**. Kotak hijau = kosong, merah = terisi. Jumlah slot tersedia tampil di atas foto, dan detail per slot ada di tabel bawah.

## API

| Method | Endpoint | Keterangan |
|---|---|---|
| GET | `/api/status` | Model yang termuat dan device (CPU/GPU) |
| POST | `/api/predict` | Form-data: `image` (file), `model` (`mobilenet` / `cnn`), `slots` (opsional, JSON `[[x, y, w, h], ...]` dalam piksel) |

Contoh respons:

```json
{
  "mode": "slots", "model": "MobileNetV2 (transfer learning)",
  "total": 3, "empty": 2, "occupied": 1,
  "slots": [{"box": [10, 20, 40, 80], "label": "empty", "confidence": 0.97, "prob_occupied": 0.03}]
}
```

## Catatan

- Preprocessing sama dengan notebook: resize 64×64, lalu normalisasi ImageNet. Urutan kelas: `0 = empty`, `1 = occupied`.
- Web dan `train.py` memotong slot dengan cara yang sama (kotak → crop → resize 64×64), jadi model dari `train.py` langsung cocok.
- Sitasi dataset: Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. *PKLot – A robust dataset for parking lot classification*. Expert Systems with Applications, 42(11):4937-4949, 2015. (CC BY 4.0)
- Server berjalan di `127.0.0.1` (hanya komputer ini). Untuk dibuka dari perangkat lain di jaringan yang sama, ubah `host` di `app.py` menjadi `0.0.0.0`.
