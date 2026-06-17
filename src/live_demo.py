"""
Canlı webcam demo — Wakee-Reloaded ONNX modeli.

Kullanım:
    python3 live_demo.py
    python3 live_demo.py --model ../models/model.onnx

Tuşlar:
    q / ESC → çıkış
    s       → ekran görüntüsü kaydet
    h       → bilgi panelini göster/gizle
    r       → EMA sıfırla (yeniden ısın)
"""

from __future__ import annotations
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from feature_extractor import FeatureExtractor, FrameFeatures
from state_classifier import WakeeClassifier

DEFAULT_MODEL = (
    Path(__file__).resolve().parent.parent / "models" / "model.onnx"
)

COLOR_TEXT = (240, 240, 240)
COLOR_BG   = (35, 35, 40)

LABEL_COLOR = {
    "DIKKATLI":  (90, 220, 90),
    "HEYECANLI": (255, 200, 60),
    "SIKILMIS":  (60, 200, 240),
    "ANLAMAMIS": (180, 140, 255),
    "BELIRSIZ":  (180, 180, 180),
    "YOK":       (130, 130, 130),
}

LABEL_TR = {
    "DIKKATLI":  "DIKKATLI DINLIYOR",
    "HEYECANLI": "HEYECANLI",
    "SIKILMIS":  "SIKILMIS",
    "ANLAMAMIS": "KAFASI KARISIK",
    "BELIRSIZ":  "BELIRSIZ",
    "YOK":       "YUZ YOK",
}


def _label_color(label: str) -> tuple:
    if label.startswith("ISINIYOR"):
        return (180, 180, 180)
    return LABEL_COLOR.get(label, COLOR_TEXT)


def _label_tr(label: str) -> str:
    if label.startswith("ISINIYOR"):
        return label
    return LABEL_TR.get(label, label)


def draw_panel(
    img: np.ndarray,
    feats: FrameFeatures,
    label: str,
    probs: dict,
    raw_scores: dict | None,
    fps: float,
    show_panel: bool,
) -> None:
    h, w = img.shape[:2]
    color = _label_color(label)

    # ── üst şerit ─────────────────────────────────────────────────────────
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    cv2.putText(img, _label_tr(label), (20, 45),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)
    cv2.putText(img, f"{fps:5.1f} FPS", (w - 160, 45),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, COLOR_TEXT, 1, cv2.LINE_AA)

    # ── yüz kutusu + gaze + uyarı ─────────────────────────────────────────
    if feats.detected:
        x0, y0, x1, y1 = feats.bbox
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        ax = int(cx + feats.gaze_x * 80)
        ay = int(cy + feats.gaze_y * 80)
        cv2.arrowedLine(img, (cx, cy), (ax, ay), color, 2, tipLength=0.3)

        face_h = y1 - y0
        warn = None
        if face_h < h * 0.18:
            warn = "Yuze yaklas — kamera seni iyi gormuyor"
        elif face_h > h * 0.75:
            warn = "Cok yakinsin — biraz uzaklas"
        elif cx < w * 0.15 or cx > w * 0.85:
            warn = "Kameranin ortasina dogru gel"
        if warn:
            cv2.putText(img, warn, (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 200, 240), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "Kameraya bak — yuz araniyor",
                    (20, 95), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (60, 200, 240), 2, cv2.LINE_AA)

    if not show_panel:
        return

    # ── alt panel ─────────────────────────────────────────────────────────
    panel_h = 220
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    col_w = w // 2

    # ---- sol: sınıf olasılıkları ----
    y = h - panel_h + 26
    cv2.putText(img, "Sinif olasiliklari (Wakee)", (12, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)
    y += 24
    bar_x = 140
    bar_w = col_w - bar_x - 20
    for lbl in WakeeClassifier.LABELS:
        p = float(probs.get(lbl, 0.0))
        c = LABEL_COLOR.get(lbl, COLOR_TEXT)
        cv2.putText(img, f"{lbl:<10} {p*100:5.1f}%", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(img, (bar_x, y - 13), (bar_x + bar_w, y), (70, 70, 75), 1)
        fill = int(bar_w * max(0.0, min(1.0, p)))
        cv2.rectangle(img, (bar_x, y - 13), (bar_x + fill, y), c, -1)
        y += 28

    # ---- sağ: ham DAiSEE skorları ----
    y = h - panel_h + 26
    cv2.putText(img, "DAiSEE ham skorlar (0-3)", (col_w + 12, y),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, COLOR_TEXT, 1, cv2.LINE_AA)
    y += 24

    score_keys = [
        ("boredom",      "Sikilma",    (60, 200, 240)),
        ("confusion",    "Karisiklik", (180, 140, 255)),
        ("engagement",   "Katilim",    (90, 220, 90)),
        ("frustration",  "Hayal Kir.", (255, 120, 80)),
    ]
    bar_x2 = col_w + 155
    bar_w2 = w - bar_x2 - 20
    for key, name, c in score_keys:
        v = float(raw_scores.get(key, 0.0)) if raw_scores else 0.0
        cv2.putText(img, f"{name:<11} {v:.2f}", (col_w + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.rectangle(img, (bar_x2, y - 13), (bar_x2 + bar_w2, y), (70, 70, 75), 1)
        fill2 = int(bar_w2 * max(0.0, min(1.0, v / 3.0)))
        cv2.rectangle(img, (bar_x2, y - 13), (bar_x2 + fill2, y), c, -1)
        y += 28


def main() -> None:
    ap = argparse.ArgumentParser(description="Öğrenci dikkat analizi — Wakee ONNX")
    ap.add_argument("--cam",    type=int, default=0)
    ap.add_argument("--model",  type=str, default=str(DEFAULT_MODEL))
    ap.add_argument("--width",  type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ema",    type=float, default=0.30,
                    help="EMA katsayısı (0..1, küçük=pürüzsüz)")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"Model bulunamadı: {model_path}\n"
            "HuggingFace'den indir:\n"
            "  huggingface-cli download Terorra/wakee-reloaded model.onnx "
            "--local-dir ../models --local-dir-use-symlinks False"
        )

    print(f"[wakee] Model yükleniyor: {model_path}")
    extractor = FeatureExtractor()
    clf = WakeeClassifier(str(model_path), ema_alpha=args.ema)
    print(f"[wakee] Hazır — sınıflar: {WakeeClassifier.LABELS}")

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı. --cam ile farklı indeks dene.")

    fps_buf    = deque(maxlen=30)
    show_panel = True
    last       = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            feats              = extractor(frame)
            label, probs       = clf.predict(frame, feats)
            raw                = clf.raw_scores()

            # Terminal çıktısı
            if feats.detected and label not in ("YOK", "BELIRSIZ"):
                scores_str = " | ".join(
                    f"{l}:{probs.get(l, 0.0)*100:4.1f}%"
                    for l in WakeeClassifier.LABELS
                )
                print(f"[{label:<10}] {scores_str}")

            now = time.time()
            fps_buf.append(1.0 / max(now - last, 1e-3))
            last = now
            fps  = sum(fps_buf) / len(fps_buf)

            draw_panel(frame, feats, label, probs, raw, fps, show_panel)
            cv2.imshow("Ogrenci Dikkat Analizi — Wakee", frame)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            elif k == ord("s"):
                fname = f"snap_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"[kaydedildi] {fname}")
            elif k == ord("h"):
                show_panel = not show_panel
            elif k == ord("r"):
                clf.reset()
                print("[reset] EMA sıfırlandı")
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
