"""Captura de pantalla rápida con mss y respaldo automático con Pillow."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:
    import mss  # type: ignore

    HAS_MSS = True
except ImportError:
    mss = None
    HAS_MSS = False

try:
    from PIL import ImageGrab

    HAS_PIL = True
except ImportError:
    ImageGrab = None
    HAS_PIL = False


class ScreenCapture:
    """Wrapper liviano para capturar regiones o la pantalla completa en BGR."""

    def __init__(self) -> None:
        self._sct = mss.mss() if HAS_MSS else None
        self.backend = "mss" if HAS_MSS else ("PIL.ImageGrab" if HAS_PIL else "none")
        if self.backend == "none":
            raise RuntimeError("Necesitas instalar 'mss' o 'pillow' para capturar la pantalla.")

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None

    def grab_fullscreen(self) -> tuple[np.ndarray, int, int]:
        """Devuelve (imagen_bgr, offset_left, offset_top) del monitor principal."""
        if self._sct is not None:
            mon = self._sct.monitors[1]
            raw = np.asarray(self._sct.grab(mon))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), int(mon["left"]), int(mon["top"])

        img = ImageGrab.grab()
        arr = np.asarray(img)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), 0, 0

    def grab_region(self, region: dict[str, Any]) -> np.ndarray:
        """Captura el rectángulo indicado en formato BGR."""
        left = int(region["left"])
        top = int(region["top"])
        width = int(region["width"])
        height = int(region["height"])

        if self._sct is not None:
            raw = np.asarray(
                self._sct.grab({"left": left, "top": top, "width": width, "height": height})
            )
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

        img = ImageGrab.grab(bbox=(left, top, left + width, top + height))
        arr = np.asarray(img)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
