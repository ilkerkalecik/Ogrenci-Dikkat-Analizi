import cv2
import requests
import time
import threading
import numpy as np

API_URL = "http://127.0.0.1:8000/analyze"
ANALYZE_INTERVAL = 2  # saniye

# Paylaşılan durum
latest_result = {
    "general_status": "Analiz bekleniyor...",
    "scores": {},
    "suggestions": [],
    "analyzing": False,
}
lock = threading.Lock()

SCORE_COLORS = {
    "Dikkat / Katılım":               (0, 200, 80),
    "Sıkılma":                        (0, 100, 255),
    "Anlamama / Kafa Karışıklığı":    (0, 200, 255),
    "Zorlanma / Hayal Kırıklığı":     (0, 60, 200),
}

LABEL_ORDER = [
    "Dikkat / Katılım",
    "Sıkılma",
    "Anlamama / Kafa Karışıklığı",
    "Zorlanma / Hayal Kırıklığı",
]


def analyze_frame(frame_bytes: bytes):
    files = {"file": ("frame.jpg", frame_bytes, "image/jpeg")}
    try:
        resp = requests.post(API_URL, files=files, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            with lock:
                latest_result["general_status"] = data.get("general_status", "")
                latest_result["scores"] = data.get("scores", {})
                latest_result["suggestions"] = data.get("suggestions", [])
    except Exception as e:
        with lock:
            latest_result["general_status"] = f"Hata: {e}"
    finally:
        with lock:
            latest_result["analyzing"] = False


def draw_overlay(frame: np.ndarray, result: dict) -> np.ndarray:
    h, w = frame.shape[:2]

    # Sağ panel arka planı
    panel_w = 380
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

    x = w - panel_w + 12
    y = 30

    # Başlık
    cv2.putText(frame, "DIKKAT ANALIZI", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y += 28

    # Analiz göstergesi
    if result["analyzing"]:
        cv2.putText(frame, "Analiz ediliyor...", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 0), 1)
    y += 24

    # Skorlar ve barlar
    bar_max_w = panel_w - 30
    scores = result["scores"]

    for label in LABEL_ORDER:
        if label not in scores:
            continue

        score = scores[label]["score"]
        level = scores[label]["level"]
        color = SCORE_COLORS.get(label, (200, 200, 200))

        # Etiket kısa gösterim
        short = label.split("/")[0].strip()
        cv2.putText(frame, f"{short}: {score:.2f} ({level})", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
        y += 16

        # Bar
        bar_fill = int((score / 3.0) * bar_max_w)
        cv2.rectangle(frame, (x, y), (x + bar_max_w, y + 10), (60, 60, 60), -1)
        cv2.rectangle(frame, (x, y), (x + bar_fill, y + 10), color, -1)
        y += 18

    y += 8
    cv2.line(frame, (x, y), (w - 12, y), (80, 80, 80), 1)
    y += 14

    # Genel durum
    status = result["general_status"]
    words = status.split()
    line, lines = "", []
    for word in words:
        if len(line + " " + word) > 38:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(line)

    cv2.putText(frame, "Durum:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 220, 255), 1)
    y += 16
    for ln in lines:
        cv2.putText(frame, ln, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        y += 15

    y += 6
    cv2.line(frame, (x, y), (w - 12, y), (80, 80, 80), 1)
    y += 14

    # Öneriler
    cv2.putText(frame, "Oneriler:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 220, 255), 1)
    y += 16
    for sug in result["suggestions"]:
        words2 = sug.split()
        line2, lines2 = "", []
        for word in words2:
            if len(line2 + " " + word) > 38:
                lines2.append(line2)
                line2 = word
            else:
                line2 = (line2 + " " + word).strip()
        if line2:
            lines2.append(line2)
        for ln in lines2:
            cv2.putText(frame, f"- {ln}", (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 255, 160), 1)
            y += 14
        y += 2

    # Alt bilgi
    cv2.putText(frame, "Cikis: Q", (x, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

    return frame


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera acilamadi.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    last_analyze_time = 0

    print("Kamera baslatildi. Cikmak icin Q'ya basin.")
    print(f"Her {ANALYZE_INTERVAL} saniyede bir analiz gonderiliyor...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Goruntu alinamadi.")
            break

        now = time.time()

        with lock:
            analyzing = latest_result["analyzing"]

        if not analyzing and (now - last_analyze_time) > ANALYZE_INTERVAL:
            last_analyze_time = now
            with lock:
                latest_result["analyzing"] = True

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            t = threading.Thread(target=analyze_frame, args=(buf.tobytes(),), daemon=True)
            t.start()

        with lock:
            result_copy = {
                "general_status": latest_result["general_status"],
                "scores": dict(latest_result["scores"]),
                "suggestions": list(latest_result["suggestions"]),
                "analyzing": latest_result["analyzing"],
            }

        display = draw_overlay(frame, result_copy)

        cv2.imshow("Student Attention Analysis - Canli", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
