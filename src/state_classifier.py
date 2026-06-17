"""
WakeeClassifier — Terorra/wakee-reloaded model.onnx ile öğrenci dikkat analizi.

Model: EfficientNet-B4, DAiSEE üzerinde eğitilmiş (model.onnx).
Input : [1, 3, 224, 224] RGB float32 normalised /255
Output: [1, 4] → [boredom, confusion, engagement, frustration] 0–3 arası regresyon skoru

Akış:
    frame_bgr → yüz crop (MediaPipe bbox) → 224×224 → model.onnx → 4 skor
    → daisee_to_label → DIKKATLI / HEYECANLI / SIKILMIS / ANLAMAMIS
"""

from __future__ import annotations
import numpy as np
import cv2

from dataset import LABEL_ORDER

# ONNX inference için sınıf hedef vektörleri (probs görselleştirme)
# [boredom, confusion, engagement, frustration] ideal değerleri
_CLASS_TARGETS = np.array([
    [0.0, 0.0, 2.5, 0.0],  # DIKKATLI  — yüksek engagement
    [0.0, 0.0, 3.0, 0.0],  # HEYECANLI — çok yüksek engagement
    [2.5, 0.0, 0.5, 0.5],  # SIKILMIS  — yüksek boredom
    [0.0, 2.5, 1.5, 0.0],  # ANLAMAMIS — yüksek confusion
], dtype=np.float32)


class WakeeClassifier:
    """Wakee-Reloaded ONNX modeli ile çerçeve başına sınıflandırma."""

    LABELS = LABEL_ORDER   # ["DIKKATLI", "HEYECANLI", "SIKILMIS", "ANLAMAMIS"]
    EMOJIS = {
        "DIKKATLI":  "🙂",
        "HEYECANLI": "🤩",
        "SIKILMIS":  "😒",
        "ANLAMAMIS": "🤔",
        "YOK":       "❓",
        "BELIRSIZ":  "❔",
    }

    def __init__(
        self,
        model_path: str,
        ema_alpha: float = 0.30,
        confidence_floor: float = 0.35,
        face_pad: float = 0.25,
    ):
        """
        Args:
            model_path      : wakee_reloaded.onnx yolu
            ema_alpha       : EMA yumuşatma katsayısı (0..1, küçük = pürüzsüz)
            confidence_floor: en yüksek softmax skoru bunun altındaysa BELIRSIZ
            face_pad        : bbox kenar genişletme oranı (0.25 = %25)
        """
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(model_path, sess_options=opts)
        self._input_name  = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        self.ema_alpha        = ema_alpha
        self.confidence_floor = confidence_floor
        self.face_pad         = face_pad

        self._ema_scores: np.ndarray | None = None

    def reset(self) -> None:
        self._ema_scores = None

    # ── public ───────────────────────────────────────────────────────────────

    def predict(self, frame_bgr: np.ndarray, feats) -> tuple[str, dict]:
        """
        Args:
            frame_bgr: OpenCV BGR kare
            feats    : FrameFeatures nesnesi (feature_extractor'dan)

        Returns:
            (label, probs)  — label: sınıf etiketi, probs: {etiket: 0.0..1.0}
        """
        zeros = {l: 0.0 for l in self.LABELS}

        if not feats.detected:
            return "YOK", zeros

        face = self._crop_face(frame_bgr, feats.bbox)
        if face is None:
            return "YOK", zeros

        # Preprocessing: BGR→RGB, resize, normalize
        rgb   = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        inp   = cv2.resize(rgb, (224, 224)).astype(np.float32) / 255.0
        inp   = inp.transpose(2, 0, 1)[np.newaxis]  # [1, 3, 224, 224]

        # ONNX inference
        raw = self._session.run(
            [self._output_name], {self._input_name: inp}
        )[0][0]  # [boredom, confusion, engagement, frustration]
        scores = np.clip(raw, 0.0, 3.0).astype(np.float32)

        # EMA zaman yumuşatma
        if self._ema_scores is None:
            self._ema_scores = scores.copy()
        else:
            self._ema_scores = (
                self.ema_alpha * scores
                + (1.0 - self.ema_alpha) * self._ema_scores
            )

        # Görselleştirme için sınıf yakınlık olasılıkları
        probs = self._to_probs(self._ema_scores)
        best_label = max(probs, key=probs.__getitem__)
        best_p = probs[best_label]

        if best_p < self.confidence_floor:
            return "BELIRSIZ", probs

        return best_label, probs

    def raw_scores(self) -> dict[str, float] | None:
        """Son EMA skorlarını döndür (debug için)."""
        if self._ema_scores is None:
            return None
        keys = ["boredom", "confusion", "engagement", "frustration"]
        return {k: float(v) for k, v in zip(keys, self._ema_scores)}

    # ── internals ────────────────────────────────────────────────────────────

    def _crop_face(self, frame_bgr: np.ndarray,
                   bbox: tuple) -> np.ndarray | None:
        """Bbox'tan yüz bölgesini kes, kenar boşluğu ekle."""
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = bbox
        pw = int((x1 - x0) * self.face_pad)
        ph = int((y1 - y0) * self.face_pad)
        x0 = max(0, x0 - pw)
        y0 = max(0, y0 - ph)
        x1 = min(w, x1 + pw)
        y1 = min(h, y1 + ph)
        face = frame_bgr[y0:y1, x0:x1]
        return face if face.size > 0 else None

    @staticmethod
    def _to_probs(scores: np.ndarray) -> dict[str, float]:
        """4-boyutlu regresyon skorunu sınıf olasılıklarına çevir.

        Her sınıfın 'ideal' DAiSEE vektörüne L2 uzaklığı → negatif exp softmax.
        """
        dists = np.linalg.norm(_CLASS_TARGETS - scores[np.newaxis], axis=1)
        exp   = np.exp(-dists)
        softmax = exp / (exp.sum() + 1e-9)
        return {l: float(p) for l, p in zip(LABEL_ORDER, softmax)}
