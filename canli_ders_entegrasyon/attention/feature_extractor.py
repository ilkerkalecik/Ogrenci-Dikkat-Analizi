"""
Per-frame feature extraction with MediaPipe Tasks API (FaceLandmarker).

Outputs:
- head pose (yaw, pitch, roll) in degrees  ← facial transformation matrix
- gaze vector (horizontal, vertical) relative to head
- EAR (eye aspect ratio) — proxy for eye openness / drowsiness
- MAR (mouth aspect ratio) — proxy for yawn / talking
- mouth corner lift — proxy for smile vs frown
- eyebrow raise — proxy for surprise / confusion
- face bbox

Önkoşul:
    ../models/face_landmarker.task  (otomatik kontrol edilir; yoksa README'ye bak)
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import time
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

# Eye landmarks (MediaPipe Face Mesh — 478 nokta — index sabit)
_LEFT_EYE  = {"outer": 33,  "inner": 133, "top1": 159, "top2": 158, "bot1": 145, "bot2": 153}
_RIGHT_EYE = {"outer": 263, "inner": 362, "top1": 386, "top2": 385, "bot1": 374, "bot2": 380}
_LEFT_IRIS_CENTER  = 468
_RIGHT_IRIS_CENTER = 473

_MOUTH = {"left": 61, "right": 291, "top": 13, "bot": 14, "topOut": 0, "botOut": 17}
_LEFT_BROW  = 105
_RIGHT_BROW = 334


@dataclass
class FrameFeatures:
    detected: bool
    yaw: float = 0.0       # +sağ, -sol (derece)
    pitch: float = 0.0     # +aşağı, -yukarı
    roll: float = 0.0
    gaze_x: float = 0.0    # -1 sol, +1 sağ
    gaze_y: float = 0.0    # -1 yukarı, +1 aşağı
    ear: float = 0.0       # eye aspect ratio (kapalı ~0, açık ~0.3)
    mar: float = 0.0       # mouth aspect ratio
    smile: float = 0.0
    brow_raise: float = 0.0
    bbox: tuple = (0, 0, 0, 0)

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.yaw, self.pitch, self.roll,
            self.gaze_x, self.gaze_y,
            self.ear, self.mar, self.smile, self.brow_raise,
        ], dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        return ["yaw", "pitch", "roll", "gaze_x", "gaze_y",
                "ear", "mar", "smile", "brow_raise"]


class FeatureExtractor:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH,
                 running_mode: str = "video",
                 enhance: bool = True,
                 retention_frames: int = 10):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"face_landmarker.task bulunamadı: {model_path}\n"
                "İndir:  curl -L -o models/face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )

        rm = {
            "image": mp_vision.RunningMode.IMAGE,
            "video": mp_vision.RunningMode.VIDEO,
        }[running_mode]

        # Düşük eşikler: yan profil, kısmi yüz, düşük ışıkta da yakalasın.
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=rm,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self._mode = running_mode
        self._t0 = time.time()
        self._enhance = enhance
        # düşük ışık / kontrast eşitleme — sadece L (luminance) kanalında
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Detection retention: birkaç karelik kayıpta son geçerli sonucu döndür
        # (öğrenci bir an gözünü kırptığında / kafasını çevirdiğinde
        # bütün buffer'ı bozmasın)
        self._retention_frames = retention_frames
        self._last_feats: FrameFeatures | None = None
        self._miss_count = 0

    def close(self):
        self._landmarker.close()

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """LAB uzayında CLAHE — düşük ışıkta yüz kontrastı belirginleşir."""
        if not self._enhance:
            return frame_bgr
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def __call__(self, frame_bgr: np.ndarray) -> FrameFeatures:
        frame_bgr = self._preprocess(frame_bgr)
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._mode == "video":
            ts_ms = int((time.time() - self._t0) * 1000)
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            # Kısa süreli kayıpta son geçerli sonuca tutun
            self._miss_count += 1
            if self._last_feats is not None and self._miss_count <= self._retention_frames:
                return self._last_feats
            return FrameFeatures(detected=False)

        lm = result.face_landmarks[0]
        pts2d = np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float64)

        # head pose from facial transformation matrix
        if result.facial_transformation_matrixes:
            M = np.array(result.facial_transformation_matrixes[0])
            yaw, pitch, roll = _matrix_to_euler(M[:3, :3])
        else:
            yaw, pitch, roll = 0.0, 0.0, 0.0

        gx, gy = self._gaze(pts2d)
        ear = (self._ear(pts2d, _LEFT_EYE) + self._ear(pts2d, _RIGHT_EYE)) / 2.0
        mar = self._mar(pts2d)
        smile = self._smile(pts2d)
        brow = self._brow_raise(pts2d)
        bbox = self._bbox(pts2d, w, h)

        feats = FrameFeatures(
            detected=True,
            yaw=yaw, pitch=pitch, roll=roll,
            gaze_x=gx, gaze_y=gy,
            ear=ear, mar=mar, smile=smile, brow_raise=brow,
            bbox=bbox,
        )
        self._last_feats = feats
        self._miss_count = 0
        return feats

    # ---------- internals ----------
    @staticmethod
    def _bbox(pts2d, w, h) -> tuple:
        x0, y0 = pts2d.min(0); x1, y1 = pts2d.max(0)
        return (int(max(0, x0)), int(max(0, y0)),
                int(min(w, x1)), int(min(h, y1)))

    @staticmethod
    def _gaze(pts2d) -> tuple[float, float]:
        def eye_gaze(eye_idx, iris_idx):
            outer = pts2d[eye_idx["outer"]]; inner = pts2d[eye_idx["inner"]]
            top   = pts2d[eye_idx["top1"]];  bot   = pts2d[eye_idx["bot1"]]
            iris  = pts2d[iris_idx]
            cx = (outer[0] + inner[0]) / 2.0
            cy = (top[1]   + bot[1])   / 2.0
            ew = abs(inner[0] - outer[0]) + 1e-6
            eh = abs(bot[1]   - top[1])   + 1e-6
            return (iris[0] - cx) / (ew / 2.0), (iris[1] - cy) / (eh / 2.0)
        lx, ly = eye_gaze(_LEFT_EYE, _LEFT_IRIS_CENTER)
        rx, ry = eye_gaze(_RIGHT_EYE, _RIGHT_IRIS_CENTER)
        return float(np.clip((lx + rx) / 2.0, -1.5, 1.5)), \
               float(np.clip((ly + ry) / 2.0, -1.5, 1.5))

    @staticmethod
    def _ear(pts2d, eye: dict) -> float:
        p1 = pts2d[eye["outer"]]; p4 = pts2d[eye["inner"]]
        p2 = pts2d[eye["top1"]];  p3 = pts2d[eye["top2"]]
        p6 = pts2d[eye["bot1"]];  p5 = pts2d[eye["bot2"]]
        v1 = np.linalg.norm(p2 - p6)
        v2 = np.linalg.norm(p3 - p5)
        h  = np.linalg.norm(p1 - p4) + 1e-6
        return float((v1 + v2) / (2.0 * h))

    @staticmethod
    def _mar(pts2d) -> float:
        l = pts2d[_MOUTH["left"]]; r = pts2d[_MOUTH["right"]]
        t = pts2d[_MOUTH["top"]];  b = pts2d[_MOUTH["bot"]]
        h = np.linalg.norm(t - b); w = np.linalg.norm(l - r) + 1e-6
        return float(h / w)

    @staticmethod
    def _smile(pts2d) -> float:
        l = pts2d[_MOUTH["left"]]; r = pts2d[_MOUTH["right"]]
        top = pts2d[_MOUTH["topOut"]]; bot = pts2d[_MOUTH["botOut"]]
        face_h = abs(bot[1] - top[1]) + 1e-6
        corner_y = (l[1] + r[1]) / 2.0
        ref_y    = (top[1] + bot[1]) / 2.0
        return float((ref_y - corner_y) / face_h)

    @staticmethod
    def _brow_raise(pts2d) -> float:
        lb = pts2d[_LEFT_BROW]; rb = pts2d[_RIGHT_BROW]
        le_top = pts2d[_LEFT_EYE["top1"]]; re_top = pts2d[_RIGHT_EYE["top1"]]
        le_w = abs(pts2d[_LEFT_EYE["outer"]][0]  - pts2d[_LEFT_EYE["inner"]][0])  + 1e-6
        re_w = abs(pts2d[_RIGHT_EYE["outer"]][0] - pts2d[_RIGHT_EYE["inner"]][0]) + 1e-6
        ld = (le_top[1] - lb[1]) / le_w
        rd = (re_top[1] - rb[1]) / re_w
        return float((ld + rd) / 2.0)


def _matrix_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 rotasyon → (yaw, pitch, roll) derece."""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(-R[2, 0], sy)
        yaw   = math.atan2(R[1, 0], R[0, 0])
        roll  = math.atan2(R[2, 1], R[2, 2])
    else:
        pitch = math.atan2(-R[2, 0], sy); yaw = 0.0
        roll  = math.atan2(-R[1, 2], R[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


if __name__ == "__main__":
    # Hızlı sanity check.
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı.")
    fx = FeatureExtractor()
    try:
        for _ in range(5):
            ok, frame = cap.read()
            if not ok:
                continue
            feats = fx(frame)
            print({k: (round(v, 3) if isinstance(v, float) else v)
                   for k, v in asdict(feats).items() if k != "bbox"})
    finally:
        cap.release()
        fx.close()
