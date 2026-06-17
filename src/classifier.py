"""
WakeeAnalyzer — Terorra/wakee-reloaded model.onnx tabanlı öğrenci dikkat analizi.

Akış:
    BGR frame
        → MediaPipe yüz tespiti (face_landmarker.task)
        → yüz crop → resize 256 → center crop 224 → ImageNet normalize
        → model.onnx (CoreML/CPU)
        → [boredom, confusion, engagement, frustration] (0–3)
        → etiket eşleme → AnalysisResult
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ── Sabitler ──────────────────────────────────────────────────────────────────

_SRC = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL     = _SRC / "model.onnx"
DEFAULT_FACE_TASK = _SRC / "face_landmarker.task"

LABELS     = ["DIKKATLI", "HEYECANLI", "SIKILMIS", "ANLAMAMIS"]
SCORE_KEYS = ["boredom", "confusion", "engagement", "frustration"]

# ImageNet normalizasyon (config.json'dan)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Sınıf görselleştirme için hedef vektörler [b, c, e, f]
_TARGETS = np.array([
    [0.0, 0.0, 2.5, 0.0],   # DIKKATLI
    [0.0, 0.0, 3.0, 0.0],   # HEYECANLI
    [2.5, 0.0, 0.5, 0.5],   # SIKILMIS
    [0.0, 2.5, 1.5, 0.0],   # ANLAMAMIS
], dtype=np.float32)


# ── Etiket eşleme ─────────────────────────────────────────────────────────────

def _to_label(b: float, c: float, e: float, f: float) -> str:
    scores = np.array([b, c, e, f], dtype=np.float32)
    dists = np.linalg.norm(_TARGETS - scores, axis=1)
    return LABELS[int(np.argmin(dists))]


def _to_probs(scores: np.ndarray) -> dict[str, float]:
    dists   = np.linalg.norm(_TARGETS - scores, axis=1)
    exp     = np.exp(-dists)
    softmax = exp / (exp.sum() + 1e-9)
    return {l: float(p) for l, p in zip(LABELS, softmax)}


# ── Sonuç nesnesi ─────────────────────────────────────────────────────────────

@dataclass
class AnalysisResult:
    detected : bool  = False
    label    : str   = "YOK"
    scores   : dict  = field(default_factory=dict)
    probs    : dict  = field(default_factory=dict)
    bbox     : tuple | None = None
    confident: bool  = False


# ── Ana sınıf ─────────────────────────────────────────────────────────────────

class WakeeAnalyzer:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        face_task:  str | Path = DEFAULT_FACE_TASK,
        ema_alpha: float = 0.30,
        confidence_floor: float = 0.28,
        face_pad: float = 0.28,
    ):
        model_path = Path(model_path)
        face_task  = Path(face_task)

        if not model_path.exists():
            raise FileNotFoundError(f"model.onnx bulunamadı: {model_path}")
        if not face_task.exists():
            raise FileNotFoundError(f"face_landmarker.task bulunamadı: {face_task}")

        # ── ONNX — CoreML önce, CPU fallback ──────────────────────────────────
        providers = (
            ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            if "CoreMLExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._sess    = ort.InferenceSession(str(model_path),
                                              sess_options=opts,
                                              providers=providers)
        self._inp     = self._sess.get_inputs()[0].name
        self._out     = self._sess.get_outputs()[0].name
        print(f"[Wakee] ONNX provider: {self._sess.get_providers()[0]}")

        # ── MediaPipe FaceLandmarker ───────────────────────────────────────────
        opts_mp = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(face_task)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts_mp)
        self._t0 = time.time()

        self.ema_alpha        = ema_alpha
        self.confidence_floor = confidence_floor
        self.face_pad         = face_pad

        self._ema: np.ndarray | None = None

    def close(self):
        self._landmarker.close()

    def reset(self):
        self._ema = None

    # ── public ────────────────────────────────────────────────────────────────

    def analyze(self, frame_bgr: np.ndarray) -> AnalysisResult:
        bbox = self._detect(frame_bgr)
        if bbox is None:
            self._ema = None
            return AnalysisResult(detected=False, label="YOK")

        face = self._crop(frame_bgr, bbox)
        if face is None:
            return AnalysisResult(detected=False, label="YOK")

        raw = self._infer(face)   # [boredom, confusion, engagement, frustration]

        if self._ema is None:
            self._ema = raw.copy()
        else:
            self._ema = self.ema_alpha * raw + (1 - self.ema_alpha) * self._ema

        b, c, e, f = self._ema
        label = _to_label(b, c, e, f)
        probs = _to_probs(self._ema)
        best  = max(probs.values())

        return AnalysisResult(
            detected  = True,
            label     = label if best >= self.confidence_floor else "BELIRSIZ",
            scores    = {k: float(v) for k, v in zip(SCORE_KEYS, self._ema)},
            probs     = probs,
            bbox      = bbox,
            confident = best >= self.confidence_floor,
        )

    # ── internals ─────────────────────────────────────────────────────────────

    def _detect(self, frame_bgr: np.ndarray) -> tuple | None:
        h, w = frame_bgr.shape[:2]
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms    = int((time.time() - self._t0) * 1000)
        result   = self._landmarker.detect_for_video(mp_img, ts_ms)

        if not result.face_landmarks:
            return None

        lm   = result.face_landmarks[0]
        xs   = [p.x * w for p in lm]
        ys   = [p.y * h for p in lm]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

    def _crop(self, frame_bgr: np.ndarray, bbox: tuple) -> np.ndarray | None:
        fh, fw = frame_bgr.shape[:2]
        x0, y0, x1, y1 = bbox
        pw = int((x1 - x0) * self.face_pad)
        ph = int((y1 - y0) * self.face_pad)
        x0, y0 = max(0, x0 - pw), max(0, y0 - ph)
        x1, y1 = min(fw, x1 + pw), min(fh, y1 + ph)
        crop = frame_bgr[y0:y1, x0:x1]
        return crop if crop.size > 0 else None

    def _infer(self, face_bgr: np.ndarray) -> np.ndarray:
        # resize → 256 → center crop → 224 (config.json)
        rgb    = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rgb256 = cv2.resize(rgb, (256, 256))
        off    = (256 - 224) // 2
        rgb224 = rgb256[off:off + 224, off:off + 224]

        # [H,W,C] → [C,H,W] float32 /255 → ImageNet normalize
        t = rgb224.astype(np.float32).transpose(2, 0, 1) / 255.0
        t = (t - _MEAN) / _STD
        inp = t[np.newaxis]   # [1, 3, 224, 224]

        out = self._sess.run([self._out], {self._inp: inp})[0][0]
        return np.clip(out, 0.0, 3.0).astype(np.float32)
