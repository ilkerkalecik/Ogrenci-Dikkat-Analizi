# Öğrenci Dikkat Analizi

Canlı ders sırasında webcam görüntüsünden öğrencinin **dikkat / sıkılma / kafa karışıklığı / zorlanma** durumunu gerçek zamanlı tahmin eden derin öğrenme tabanlı sistem. DAiSEE veri seti üzerinde eğitilmiş EfficientNet-B4 (Wakee-Reloaded) modeli + MediaPipe yüz / poz landmark'larını birleştirir.

## Özellikler

- 🎥 **Canlı webcam analizi** — OpenCV UI, EMA ile yumuşatılmış skorlar
- 🧠 **İki çalışma modu**:
  - Kural tabanlı (eğitim gerektirmez, anında çalışır)
  - Sinir ağı tabanlı (DAiSEE üzerinde fine-tune edilmiş ONNX / PyTorch)
- 🌐 **REST API** (FastAPI) — görüntü yükle, JSON skorları ve öneri al
- 👤 **MediaPipe yüz + poz** — baş yönü, gaze, EAR, MAR, smile, brow özellikleri
- 🎯 **YOLOv8** ile vücut algılama (otomatik indirilir)

## Sınıflar

| Etiket | Tetikleyici |
|---|---|
| 🙂 **DIKKATLI** | Ekrana bakıyor, gözler açık |
| 🤩 **HEYECANLI** | Gülümsüyor + dikkatli |
| 😒 **SIKILMIS** | Esneme, yarı kapalı göz, ilgisiz |
| 🤔 **ANLAMAMIS** | Kafa karışık, kaş kalkık |
| 😴 **UYUYOR** | Birkaç saniye göz kapalı |
| 🙄 **DAGINIK** | Başka tarafa bakıyor |
| ❓ **YOK** | Yüz bulunamadı |

## Mimari

```
┌────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌──────────┐
│  Webcam    │ → │ FeatureExtractor│ → │ WakeeClassifier  │ → │ OpenCV UI│
│  (cv2)     │   │ (MediaPipe Face │   │   (ONNX / PT)    │   │ + emoji  │
│            │   │  Landmarker)    │   │                  │   │          │
└────────────┘   └─────────────────┘   └──────────────────┘   └──────────┘
```

## Klasör Yapısı

```
.
├── README.md
├── requirements.txt
├── src/                            # Ana kaynak kodu
│   ├── live_demo.py                # ONNX tabanlı canlı webcam demo
│   ├── app.py                      # Yeni çoklu sinyal canlı uygulama
│   ├── feature_extractor.py        # MediaPipe → 9 boyutlu özellik
│   ├── state_classifier.py         # Kural tabanlı + neural sınıflandırıcı
│   ├── classifier.py               # WakeeAnalyzer (ONNX inference)
│   ├── body_detector.py            # YOLOv8 vücut davranışı
│   ├── face_signal_detector.py     # Yüz mikro sinyalleri
│   ├── text_renderer.py            # Türkçe metin / overlay
│   ├── model.py                    # PyTorch EngagementNet
│   ├── dataset.py                  # DAiSEE → 6 sınıf eşleme
│   ├── extract_features.py         # Video → .npz cache
│   ├── train.py                    # Eğitim döngüsü
│   └── student_attention_api/      # FastAPI REST servisi
│       ├── main.py
│       └── camera_test.py
├── canli_ders_entegrasyon/         # Bağımsız canlı ders entegrasyonu
│   ├── attention/                  # app, classifier, detector...
│   ├── models/                     # MediaPipe + ONNX model dosyaları
│   └── requirements.txt
├── models/                         # Eğitilmiş ağırlıklar (indirilmeli)
│   ├── face_landmarker.task
│   ├── pose_landmarker_lite.task
│   ├── engagement.pt
│   └── model.onnx                  # ← ayrı indirilir
├── data/
│   ├── DAiSEE/                     # ← formdan indir, buraya çıkar
│   └── features/                   # extract_features.py çıktısı
└── notebooks/
```

## Kurulum

### 1. Sistem gereksinimleri
- Python **3.11+** (test edilen sürüm: 3.14, macOS Apple Silicon)
- Webcam (canlı demo için)
- macOS / Linux / Windows

### 2. Bağımlılıkları kur

```bash
pip3 install -r requirements.txt
```

> **Not:** `fer` paketi Python 3.13+ üzerinde derlenmiyor; aynı duygu sinyalleri MediaPipe landmark geometrisinden çıkarılıyor, FER opsiyonel.

### 3. Küçük modelleri indir

```bash
# MediaPipe face landmark (3.7 MB)
mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# MediaPipe pose landmark (5.5 MB)
curl -L -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

### 4. Büyük modeli indir (Wakee-Reloaded ONNX, ~70 MB)

DAiSEE üstünde fine-tune edilmiş EfficientNet-B4. HuggingFace üzerinden indir:

```bash
# Hugging Face CLI kuruluysa
huggingface-cli download Terorra/wakee-reloaded model.onnx --local-dir models/

# Veya doğrudan
curl -L -o models/model.onnx \
  https://huggingface.co/Terorra/wakee-reloaded/resolve/main/model.onnx
```

> **YOLOv8** (`yolov8n.pt`, 6.5 MB) ilk çalıştırmada Ultralytics tarafından otomatik indirilir.

## Çalıştırma

### Canlı webcam demo

```bash
cd src
python3 live_demo.py
```

| Parametre | Açıklama |
|---|---|
| `--cam 0/1` | Kamera indeksi |
| `--width 1280 --height 720` | Çözünürlük |
| `--model ../models/model.onnx` | ONNX model yolu |

**Tuşlar:** `q` çık · `s` ekran görüntüsü · `h` panel aç/kapat · `r` EMA sıfırla

### Çoklu sinyal canlı uygulama (yeni)

```bash
cd src
python3 app.py
```

Webcam + ONNX dikkat skoru + YOLO vücut davranışı + yüz mikro sinyallerini birlikte gösterir.

### REST API (FastAPI)

```bash
cd src/student_attention_api
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API uç noktaları:
- `GET /` — sağlık kontrolü
- `POST /analyze` — `multipart/form-data` ile görüntü yükle, JSON sonuç al

Örnek istek:
```bash
curl -X POST -F "file=@ogrenci.jpg" http://localhost:8000/analyze
```

Cevap:
```json
{
  "success": true,
  "scores": {
    "Dikkat / Katılım": { "score": 2.45, "level": "Yüksek" },
    "Sıkılma":          { "score": 0.32, "level": "Çok düşük" },
    ...
  },
  "general_status": "Öğrenci dikkatli ve dersi takip ediyor görünüyor.",
  "suggestions": ["..."]
}
```

## Modeli yeniden eğitmek (opsiyonel)

### 1. DAiSEE'yi al
Doğrudan indirme yok — form doldurmak gerekiyor.

- 📋 [Form linki](https://docs.google.com/forms/d/e/1FAIpQLSeRIjWnqBNqhFaIMnmUshkQJ6gH_HWuN425JRK_WYTPJ1pSHQ/viewform)
- 📦 Boyut: ~15 GB
- 📑 İçerik: 9.068 klip × 10 sn, 112 kullanıcı, etiketler: Boredom / Engagement / Confusion / Frustration (her biri 0..3)

```
data/DAiSEE/
├── DataSet/{Train,Validation,Test}/<userID>/<sessionID>/<clipID>/<clipID>.avi
└── Labels/{TrainLabels.csv, ValidationLabels.csv, TestLabels.csv}
```

### 2. Özellikleri çıkar (bir kez)
```bash
cd src
python3 extract_features.py \
    --daisee-root ../data/DAiSEE \
    --out         ../data/features \
    --num-samples 30
```
M2 üzerinde ~35-45 dk sürer.

### 3. Eğit
```bash
python3 train.py --epochs 30 --batch-size 64
```
Apple Silicon'da otomatik MPS, NVIDIA'da CUDA, yoksa CPU.

### 4. Eğitilmiş modeli kullan
```bash
python3 live_demo.py --model ../models/engagement.pt
```

## DAiSEE → 6 sınıf eşleme

`src/dataset.py:daisee_to_label`:

| Koşul | Sınıf |
|---|---|
| confusion ≥ 2 ve boredom < 2 | ANLAMAMIS |
| boredom ≥ 2 ve engagement ≤ 1 | SIKILMIS |
| engagement = 3 ve frustration = 0 | HEYECANLI |
| engagement ≥ 1 | DIKKATLI |
| engagement = 0 | SIKILMIS |

UYUYOR ve DAGINIK kural tabanlı feature'lardan (EAR + yaw/pitch/gaze) doğrudan tetiklenir.

## İpuçları

- **Düşük ışıkta** kameranın önüne lamba koy; gaze tahmini çok daha kararlı olur.
- **Gözlük** kullanıyorsan EAR biraz değişir; gerekirse `Thresholds.eye_closed`'u `0.20`'ye al.
- **FPS düşükse** `live_demo.py --width 640 --height 360` ile küçült.

## Lisans

MIT

## Atıf

```bibtex
@software{ogrenci_dikkat_analizi,
  author = {İlker Kalecik},
  title  = {Öğrenci Dikkat Analizi — Derin sinir ağları tabanlı canlı model},
  year   = {2026}
}
```
