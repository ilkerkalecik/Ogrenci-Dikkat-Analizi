"""
Yüz sinyali tespiti — FeatureExtractor çıktılarından kural tabanlı durum.

Tespit edilen durumlar:
    ESNEME          — MAR (ağız açıklığı) yüksek, belirli süre devam ediyor
    GOZLER_KAPANIYOR — EAR (göz açıklığı) düşük, belirli süre devam ediyor
    DIKKATSIZ       — yaw (baş yön açısı) eşiği aştı, belirli süre devam ediyor
    NORMAL          — hiçbiri yok

Öncelik: GOZLER_KAPANIYOR > ESNEME > DIKKATSIZ > NORMAL

Not: Bu sınıf kendi içinde FeatureExtractor çalıştırır.
     app.py'de WakeeAnalyzer ile paralel kullanılır.
"""

from __future__ import annotations
from collections import deque
from pathlib import Path

import numpy as np

from feature_extractor import FeatureExtractor, FrameFeatures

# ── Eşikler ───────────────────────────────────────────────────────────────────

EAR_CLOSED_THRESH   = 0.20   # göz bu değerin altında → kapanıyor
EAR_FRAMES_NEEDED   = 5      # kaç ardışık kare

MAR_YAWN_THRESH     = 0.50   # ağız bu değerin üstünde → esneme
MAR_FRAMES_NEEDED   = 6

YAW_AWAY_THRESH     = 35.0   # derece — bu kadar döndü → başka yere bakıyor
YAW_FRAMES_NEEDED   = 8


class FaceSignal:
    NORMAL            = "NORMAL"
    ESNEME            = "ESNEME"
    GOZLER_KAPANIYOR  = "GOZLER_KAPANIYOR"
    DIKKATSIZ         = "DIKKATSIZ"


class FaceSignalDetector:
    """
    FeatureExtractor'ı sarar; her karede yüz sinyalini döndürür.

    Args:
        face_task    : face_landmarker.task dosya yolu
        history_len  : kaç karelik geçmiş tutulsun (rolling buffer)
    """

    def __init__(
        self,
        face_task: str | Path | None = None,
        history_len: int = 15,
    ):
        kwargs = {}
        if face_task is not None:
            kwargs["model_path"] = face_task

        self._fx = FeatureExtractor(running_mode="video", enhance=True,
                                    retention_frames=3, **kwargs)

        # Kayan pencere — son N karedeki değerler
        self._ear_buf: deque[float] = deque(maxlen=history_len)
        self._mar_buf: deque[float] = deque(maxlen=history_len)
        self._yaw_buf: deque[float] = deque(maxlen=history_len)

        # Ard arda tetiklenen kare sayaçları
        self._ear_low_streak  = 0
        self._mar_high_streak = 0
        self._yaw_away_streak = 0

    def close(self):
        self._fx.close()

    def detect(self, frame_bgr: np.ndarray) -> FaceSignal:
        feats: FrameFeatures = self._fx(frame_bgr)

        if not feats.detected:
            # Tespit yoksa sıfırla — eski streak'leri koruma
            self._ear_low_streak  = 0
            self._mar_high_streak = 0
            self._yaw_away_streak = 0
            return FaceSignal.NORMAL

        ear = feats.ear
        mar = feats.mar
        yaw = abs(feats.yaw)

        self._ear_buf.append(ear)
        self._mar_buf.append(mar)
        self._yaw_buf.append(yaw)

        # ── Göz kapanma sayacı ─────────────────────────────────────────────
        if ear < EAR_CLOSED_THRESH:
            self._ear_low_streak += 1
        else:
            self._ear_low_streak = 0

        # ── Esneme sayacı ──────────────────────────────────────────────────
        if mar > MAR_YAWN_THRESH:
            self._mar_high_streak += 1
        else:
            self._mar_high_streak = 0

        # ── Başka yöne bakma sayacı ────────────────────────────────────────
        if yaw > YAW_AWAY_THRESH:
            self._yaw_away_streak += 1
        else:
            self._yaw_away_streak = 0

        # ── Öncelik sırası ─────────────────────────────────────────────────
        if self._ear_low_streak >= EAR_FRAMES_NEEDED:
            return FaceSignal.GOZLER_KAPANIYOR
        if self._mar_high_streak >= MAR_FRAMES_NEEDED:
            return FaceSignal.ESNEME
        if self._yaw_away_streak >= YAW_FRAMES_NEEDED:
            return FaceSignal.DIKKATSIZ
        return FaceSignal.NORMAL

    @property
    def last_feats(self) -> FrameFeatures | None:
        return self._fx._last_feats
