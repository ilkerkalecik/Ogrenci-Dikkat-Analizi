"""
PIL tabanlı Türkçe karakter destekli metin renderer.

Kullanım:
    # Tek metin (eski yöntem, yavaş):
    put_text(img, "DİKKATLİ", (x, y), 24, color)

    # Batch (önerilen — frame başına tek PIL dönüşümü):
    with FrameCanvas(img) as canvas:
        canvas.text("DİKKATLİ", (x, y), 24, color)
        canvas.text("FPS: 30",  (x2, y2), 16, color2)
"""

from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Font öncelik sırası — ilk bulunan kullanılır
_FONT_CANDIDATES = [
    "/Library/Fonts/Arial Unicode.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
]

_font_path: str | None = None
for _fp in _FONT_CANDIDATES:
    if Path(_fp).exists():
        _font_path = _fp
        break

_cache: dict[int, ImageFont.FreeTypeFont] = {}


def _get_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _cache:
        if _font_path:
            _cache[size] = ImageFont.truetype(_font_path, size)
        else:
            _cache[size] = ImageFont.load_default()
    return _cache[size]


def put_text(
    img: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_size: int,
    color: tuple[int, int, int],   # BGR
    bold: bool = False,
) -> None:
    """
    img üzerine Türkçe destekli metin çizer (in-place).

    Args:
        img       : OpenCV BGR görüntü
        text      : Çizilecek metin
        pos       : (x, y) sol-üst köşe
        font_size : Piksel cinsinden yazı boyutu
        color     : BGR renk
        bold      : Kalın yazı için bir piksel sağa-aşağı kopyala (fake bold)
    """
    font = _get_font(font_size)
    rgb_color = (color[2], color[1], color[0])  # BGR → RGB

    # Metin boyutunu ölç
    bbox = font.getbbox(text)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    if tw <= 0 or th <= 0:
        return

    x, y = pos
    h_img, w_img = img.shape[:2]

    # Görüntü sınırlarını aşan bölgeyi kırp
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(x + tw + 4, w_img)
    y1 = min(y + th + 4, h_img)
    if x1 <= x0 or y1 <= y0:
        return

    # Sadece ilgili bölgeyi PIL'e aktar
    roi_bgr = img[y0:y1, x0:x1]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    pil_roi = Image.fromarray(roi_rgb)
    draw = ImageDraw.Draw(pil_roi)

    ox = x0 - x  # offset (negatif olabilir — kırpma varsa)
    oy = y0 - y

    if bold:
        draw.text((-ox + 1, -oy + 1), text, font=font, fill=rgb_color)
    draw.text((-ox, -oy), text, font=font, fill=rgb_color)

    img[y0:y1, x0:x1] = cv2.cvtColor(np.array(pil_roi), cv2.COLOR_RGB2BGR)


def text_size(text: str, font_size: int) -> tuple[int, int]:
    """Metnin (genişlik, yükseklik) boyutunu döndürür."""
    font = _get_font(font_size)
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


class FrameCanvas:
    """
    Frame başına tek PIL dönüşümü yapan context manager.

    with FrameCanvas(img) as canvas:
        canvas.text("DİKKATLİ", (52, 14), 28, (80,210,80), bold=True)
        canvas.text(f"{fps:.1f} FPS", (x, y), 18, (120,120,120))
    # __exit__'te img in-place güncellenir
    """

    def __init__(self, img: np.ndarray):
        self._img  = img
        self._pil  = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self._draw = ImageDraw.Draw(self._pil)

    def __enter__(self) -> "FrameCanvas":
        return self

    def __exit__(self, *_):
        result = cv2.cvtColor(np.array(self._pil), cv2.COLOR_RGB2BGR)
        np.copyto(self._img, result)

    def text(
        self,
        text: str,
        pos: tuple[int, int],
        font_size: int,
        color: tuple[int, int, int],   # BGR
        bold: bool = False,
    ) -> None:
        font      = _get_font(font_size)
        rgb_color = (color[2], color[1], color[0])
        x, y      = pos
        if bold:
            self._draw.text((x + 1, y + 1), text, font=font, fill=rgb_color)
        self._draw.text((x, y), text, font=font, fill=rgb_color)
