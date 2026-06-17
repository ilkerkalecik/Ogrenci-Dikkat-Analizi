"""
Öğrenci Dikkat Analizi — Wakee model.onnx tabanlı canlı demo.

Kullanım:
    python3 app.py
    python3 app.py --cam 1 --model ../models/model.onnx

Tuşlar:
    q / ESC → çıkış
    s       → ekran görüntüsü kaydet
    h       → bilgi panelini göster/gizle
    r       → EMA sıfırla
"""

from __future__ import annotations
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from classifier import WakeeAnalyzer, AnalysisResult, LABELS, SCORE_KEYS
from body_detector import BodyDetector, BodyBehavior
from face_signal_detector import FaceSignalDetector, FaceSignal
from text_renderer import put_text, text_size, FrameCanvas

# ── Renk paleti ───────────────────────────────────────────────────────────────

C_BG      = (28, 28, 32)
C_TEXT    = (230, 230, 230)
C_DIM     = (120, 120, 120)
C_GREEN   = (80, 210, 80)
C_YELLOW  = (50, 195, 255)
C_CYAN    = (210, 200, 60)
C_PURPLE  = (200, 120, 220)
C_RED     = (70, 100, 240)
C_ORANGE  = (60, 150, 255)

LABEL_COLOR = {
    "DIKKATLI":          C_GREEN,
    "HEYECANLI":         C_YELLOW,
    "SIKILMIS":          C_CYAN,
    "ANLAMAMIS":         C_PURPLE,
    "UYUYOR":            C_RED,
    "TELEFON":           C_ORANGE,
    "ESNEME":            C_CYAN,
    "GOZLER_KAPANIYOR":  C_RED,
    "DIKKATSIZ":         C_ORANGE,
    "BELIRSIZ":          (170, 170, 170),
    "YOK":               (110, 110, 110),
}

LABEL_TR = {
    "DIKKATLI":          "DİKKATLİ DİNLİYOR",
    "HEYECANLI":         "PARMAK KALDIRDI / HEYECANLI",
    "SIKILMIS":          "SIKILMIŞ",
    "ANLAMAMIS":         "KAFASI KARIŞIK",
    "UYUYOR":            "UYUYOR",
    "TELEFON":           "TELEFON KULLANIYOR",
    "ESNEME":            "ESNİYOR",
    "GOZLER_KAPANIYOR":  "GÖZLER KAPANIYOR",
    "DIKKATSIZ":         "BAŞKA YERE BAKIYOR",
    "BELIRSIZ":          "BELİRSİZ",
    "YOK":               "YÜZ BULUNAMADI",
}

SCORE_COLOR = {
    "boredom":     C_CYAN,
    "confusion":   C_PURPLE,
    "engagement":  C_GREEN,
    "frustration": C_ORANGE,
}

SCORE_TR = {
    "boredom":     "Sikilma   ",
    "confusion":   "Karisiklik",
    "engagement":  "Katilim   ",
    "frustration": "Hayal Kir.",
}

# ── Çizim fonksiyonları ───────────────────────────────────────────────────────

def _rect(img, x0, y0, x1, y1, color, alpha=0.65):
    """Yarı saydam dikdörtgen."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _bar(img, x, y, w, h, value, max_val, color, bg=(60, 60, 65)):
    """Yatay dolum barı."""
    cv2.rectangle(img, (x, y), (x + w, y + h), bg, -1)
    fill = int(w * max(0.0, min(1.0, value / max_val)))
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)
    # İnce kenarlık
    cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 85), 1)


def draw(img: np.ndarray, result: AnalysisResult, fps: float,
         show_panel: bool) -> None:
    h, w = img.shape[:2]
    color = LABEL_COLOR.get(result.label, C_TEXT)

    # ── Geometri (dikdörtgen / çizgi / daire) — cv2 ile ─────────────────────
    _rect(img, 0, 0, w, 72, C_BG, alpha=0.80)
    dot_color = color if result.detected else (80, 80, 80)
    cv2.circle(img, (28, 36), 10, dot_color, -1)

    if result.bbox:
        x0, y0, x1, y1 = result.bbox
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        d = 18
        for (px, py, dx, dy) in [
            (x0, y0,  1,  1), (x1, y0, -1,  1),
            (x0, y1,  1, -1), (x1, y1, -1, -1),
        ]:
            cv2.line(img, (px, py), (px + dx * d, py), color, 3)
            cv2.line(img, (px, py), (px, py + dy * d), color, 3)

    if show_panel:
        panel_h = 210
        _rect(img, 0, h - panel_h, w, h, C_BG, alpha=0.82)
        col   = w // 2
        pad   = 18
        bar_w = col - pad * 2 - 100
        bar_w2 = col - pad * 2 - 75

        for i, key in enumerate(SCORE_KEYS):
            val = float(result.scores.get(key, 0.0))
            _bar(img, pad + 100, h - panel_h + 34 + i * 36, bar_w, 15, val, 3.0, SCORE_COLOR[key])

        for i, lbl in enumerate(LABELS):
            p = float(result.probs.get(lbl, 0.0))
            c = LABEL_COLOR.get(lbl, C_TEXT)
            _bar(img, col + pad + 75, h - panel_h + 34 + i * 36, bar_w2, 15, p, 1.0, c)

    # ── Metin — tek PIL dönüşümü ─────────────────────────────────────────────
    with FrameCanvas(img) as canvas:
        label_text = LABEL_TR.get(result.label, result.label)
        canvas.text(label_text, (52, 14), 28, color, bold=True)

        tw, _ = text_size(f"{fps:.1f} FPS", 18)
        canvas.text(f"{fps:.1f} FPS", (w - tw - 12, 22), 18, C_DIM)

        if not result.detected:
            canvas.text("Kameraya bak — yüz aranıyor", (20, 82), 18, C_CYAN)

        if show_panel:
            panel_h = 210
            col = w // 2; pad = 18
            bar_w  = col - pad * 2 - 100
            bar_w2 = col - pad * 2 - 75

            canvas.text("DAiSEE Model Çıktıları (0–3)", (pad, h - panel_h + 8), 14, C_DIM)
            for i, key in enumerate(SCORE_KEYS):
                val = float(result.scores.get(key, 0.0))
                y   = h - panel_h + 34 + i * 36
                canvas.text(SCORE_TR[key],  (pad, y - 13), 14, C_TEXT)
                canvas.text(f"{val:.2f}", (pad + 100 + bar_w + 6, y - 13), 13, SCORE_COLOR[key])

            canvas.text("Sınıf Olasılıkları", (col + pad, h - panel_h + 8), 14, C_DIM)
            for i, lbl in enumerate(LABELS):
                p      = float(result.probs.get(lbl, 0.0))
                c      = LABEL_COLOR.get(lbl, C_TEXT)
                active = (result.label == lbl)
                txt_c  = c if active else C_DIM
                y      = h - panel_h + 34 + i * 36
                canvas.text(lbl[:9], (col + pad, y - 13), 14, txt_c, bold=active)
                canvas.text(f"{p*100:.0f}%",
                            (col + pad + 75 + bar_w2 + 5, y - 13), 13, txt_c)

            canvas.text("Wakee-Reloaded  EfficientNet-B4  DAiSEE",
                        (pad, h - 22), 11, C_DIM)


# ── Ana döngü ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Öğrenci Dikkat Analizi")
    ap.add_argument("--cam",   type=int,   default=0)
    ap.add_argument("--model", type=str,
                    default=str(Path(__file__).resolve().parent.parent / "models" / "model.onnx"))
    ap.add_argument("--width",  type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ema",    type=float, default=0.25,
                    help="EMA yumuşatma (küçük=yavaş/pürüzsüz, büyük=hızlı/ani)")
    args = ap.parse_args()

    print(f"[+] Model yükleniyor: {args.model}")
    analyzer = WakeeAnalyzer(model_path=args.model, ema_alpha=args.ema)

    print("[+] Vücut dedektörü yükleniyor...")
    try:
        body_det = BodyDetector()
        print("[+] Vücut dedektörü hazır (poz + telefon tespiti aktif).")
    except Exception as e:
        body_det = None
        print(f"[!] Vücut dedektörü yüklenemedi, devre dışı: {e}")

    print("[+] Yüz sinyal dedektörü yükleniyor...")
    try:
        face_sig = FaceSignalDetector()
        print("[+] Yüz sinyal dedektörü hazır (esneme / göz / bakış tespiti aktif).")
    except Exception as e:
        face_sig = None
        print(f"[!] Yüz sinyal dedektörü yüklenemedi, devre dışı: {e}")

    print("[+] Hazır. Tuşlar: q=çıkış  s=ekran görüntüsü  h=panel  r=sıfırla")

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı — --cam ile farklı indeks dene.")

    fps_buf      = deque(maxlen=30)
    show_panel   = True
    t_last       = time.time()
    frame_count  = 0
    last_sig     = FaceSignal.NORMAL   # son FaceSignal sonucu

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            frame_count += 1
            result = analyzer.analyze(frame)

            # ── Yüz sinyali — her 3 karede bir çalış ─────────────────────
            if face_sig is not None:
                if frame_count % 3 == 0:
                    last_sig = face_sig.detect(frame)
                sig = last_sig
                if sig == FaceSignal.GOZLER_KAPANIYOR:
                    result.label     = "GOZLER_KAPANIYOR"
                    result.confident = True
                elif sig == FaceSignal.ESNEME:
                    result.label     = "ESNEME"
                    result.confident = True
                elif sig == FaceSignal.DIKKATSIZ:
                    result.label     = "DIKKATSIZ"
                    result.confident = True

            # ── Vücut davranışı fusion (daha yüksek öncelik) ───────────────
            if body_det is not None:
                body = body_det.detect(frame)
                if body.behavior == BodyBehavior.SLEEPING:
                    result.label     = "UYUYOR"
                    result.confident = True
                elif body.behavior == BodyBehavior.PHONE:
                    result.label     = "TELEFON"
                    result.confident = True
                elif body.behavior == BodyBehavior.HAND_RAISED:
                    result.label     = "HEYECANLI"
                    result.confident = True

                # Telefon kutusu (draw() çağrısından önce cv2 ile çiz)
                if body.phone_bbox:
                    x0, y0, x1, y1 = body.phone_bbox
                    cv2.rectangle(frame, (x0, y0), (x1, y1), C_ORANGE, 2)

            now = time.time()
            fps_buf.append(1.0 / max(now - t_last, 1e-4))
            t_last = now
            fps = sum(fps_buf) / len(fps_buf)

            draw(frame, result, fps, show_panel)
            cv2.imshow("Ogrenci Dikkat Analizi", frame)

            # Terminal çıktısı
            if result.detected and result.label not in ("YOK", "BELIRSIZ"):
                bar = " | ".join(
                    f"{k[:3].upper()}:{result.scores.get(k,0):.1f}"
                    for k in SCORE_KEYS
                )
                print(f"[{result.label:<10}]  {bar}")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                fname = f"snap_{int(time.time())}.png"
                cv2.imwrite(fname, frame)
                print(f"[kaydedildi] {fname}")
            elif key == ord("h"):
                show_panel = not show_panel
            elif key == ord("r"):
                analyzer.reset()
                print("[reset] EMA sıfırlandı")
    finally:
        cap.release()
        analyzer.close()
        if body_det is not None:
            body_det.close()
        if face_sig is not None:
            face_sig.close()
        cv2.destroyAllWindows()
        print("[+] Çıkış.")


if __name__ == "__main__":
    main()
