"""
Vücut davranış tespiti — MediaPipe PoseLandmarker + YOLOv8n (telefon).

Tespit edilen davranışlar:
    HAND_RAISED  → parmak/el kaldırma           → HEYECANLI override
    SLEEPING     → başı masaya eğik/uyuyor       → UYUYOR override
    PHONE        → telefon kullanıyor            → SIKILMIS override
    NORMAL       → herhangi bir özel durum yok   → yüz modeline bırak

Öncelik sırası: SLEEPING > PHONE > HAND_RAISED > NORMAL
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_POSE_TASK = _MODELS_DIR / "pose_landmarker_lite.task"

# COCO keypoint indices (MediaPipe PoseLandmarker sırası)
_NOSE        = 0
_L_SHOULDER  = 11
_R_SHOULDER  = 12
_L_ELBOW     = 13
_R_ELBOW     = 14
_L_WRIST     = 15
_R_WRIST     = 16


class BodyBehavior:
    NORMAL      = "NORMAL"
    HAND_RAISED = "HAND_RAISED"
    SLEEPING    = "SLEEPING"
    PHONE       = "PHONE"


@dataclass
class BodyResult:
    behavior: str = BodyBehavior.NORMAL
    pose_detected: bool = False
    phone_bbox: tuple | None = None   # (x0,y0,x1,y1) piksel


class BodyDetector:
    """
    Tek bir BGR kare alır, vücut davranışını döndürür.

    Args:
        pose_task   : pose_landmarker_lite.task dosya yolu
        yolo_every  : YOLOv8 kaç karede bir çalışsın (0 = devre dışı)
        hand_margin : El kaldırma eşiği (omuz Y'sinden ne kadar yukarı)
        sleep_margin: Uyuma eşiği (baş omuz seviyesine ne kadar yakın)
    """

    def __init__(
        self,
        pose_task: str | Path = DEFAULT_POSE_TASK,
        yolo_every: int = 5,
        pose_every: int = 2,
        hand_margin: float = 0.08,
        sleep_margin: float = 0.10,
    ):
        pose_task = Path(pose_task)
        if not pose_task.exists():
            raise FileNotFoundError(
                f"pose_landmarker_lite.task bulunamadı: {pose_task}\n"
                "İndir: curl -L -o models/pose_landmarker_lite.task "
                "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
            )

        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(pose_task)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._pose = mp_vision.PoseLandmarker.create_from_options(opts)
        self._t0 = time.time()

        self.hand_margin  = hand_margin
        self.sleep_margin = sleep_margin

        self._pose_every  = pose_every
        self._last_body: str = BodyBehavior.NORMAL

        # YOLOv8n — telefon tespiti
        self._yolo        = None
        self._yolo_every  = yolo_every
        self._frame_count = 0
        self._last_phone: tuple | None = None

        if yolo_every > 0:
            try:
                from ultralytics import YOLO
                import os
                _uc = os.path.expanduser(
                    "~/Library/Application Support/Ultralytics/yolov8n.pt")
                _model_path = _uc if os.path.exists(_uc) else "yolov8n.pt"
                self._yolo = YOLO(_model_path, verbose=False)
                self._yolo(np.zeros((64, 64, 3), dtype=np.uint8),
                           classes=[67], verbose=False)   # ısınma
            except Exception as e:
                print(f"[BodyDetector] YOLOv8 yüklenemedi, telefon tespiti devre dışı: {e}")

    def close(self):
        self._pose.close()

    def detect(self, frame_bgr: np.ndarray) -> BodyResult:
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]

        # ── Telefon tespiti (her N karede bir) ───────────────────────────────
        if self._yolo and self._frame_count % self._yolo_every == 0:
            results = self._yolo(frame_bgr, classes=[67], verbose=False, imgsz=320)
            if results and len(results[0].boxes):
                box = results[0].boxes[0].xyxy[0].cpu().numpy().astype(int)
                self._last_phone = tuple(box)
            else:
                self._last_phone = None

        phone_detected = self._last_phone is not None

        # ── Poz tespiti (her pose_every karede bir) ───────────────────────────
        if self._frame_count % self._pose_every != 0:
            behavior = self._last_body
            if phone_detected and behavior not in (BodyBehavior.SLEEPING,):
                behavior = BodyBehavior.PHONE
            return BodyResult(behavior=behavior, pose_detected=True,
                              phone_bbox=self._last_phone)

        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms  = int((time.time() - self._t0) * 1000)
        result = self._pose.detect_for_video(mp_img, ts_ms)

        if not result.pose_landmarks:
            behavior = BodyBehavior.PHONE if phone_detected else BodyBehavior.NORMAL
            self._last_body = behavior
            return BodyResult(behavior=behavior, pose_detected=False,
                              phone_bbox=self._last_phone)

        lm = result.pose_landmarks[0]

        nose       = lm[_NOSE]
        l_sh       = lm[_L_SHOULDER]
        r_sh       = lm[_R_SHOULDER]
        l_wr       = lm[_L_WRIST]
        r_wr       = lm[_R_WRIST]

        avg_sh_y   = (l_sh.y + r_sh.y) / 2.0   # normalize 0-1

        # El kaldırma: bilek omuzdan hand_margin üstünde mi?
        l_raised = (l_wr.visibility > 0.4 and
                    l_wr.y < l_sh.y - self.hand_margin)
        r_raised = (r_wr.visibility > 0.4 and
                    r_wr.y < r_sh.y - self.hand_margin)
        hand_raised = l_raised or r_raised

        # Uyuma: burun omuz seviyesine sleep_margin'den yakın ya da altında
        sleeping = (nose.visibility > 0.3 and
                    nose.y > avg_sh_y - self.sleep_margin)

        # Öncelik sırası
        if sleeping:
            behavior = BodyBehavior.SLEEPING
        elif phone_detected:
            behavior = BodyBehavior.PHONE
        elif hand_raised:
            behavior = BodyBehavior.HAND_RAISED
        else:
            behavior = BodyBehavior.NORMAL

        self._last_body = behavior
        return BodyResult(behavior=behavior, pose_detected=True,
                          phone_bbox=self._last_phone)
