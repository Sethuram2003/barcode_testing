from __future__ import annotations

import cv2
import numpy as np
import zxingcpp

from src.models import Barcode
from src.scanners.base import BaseBarcodeScanner

_FORMAT_NAMES = ("DataMatrix", "Code128", "EAN13", "UPCA", "EAN8", "UPCE")
MEDICAL_FORMATS = tuple(
    getattr(zxingcpp.BarcodeFormat, name)
    for name in _FORMAT_NAMES
    if hasattr(zxingcpp.BarcodeFormat, name)
)


def _prep(gray: np.ndarray, scale: float, pad: int = 32) -> np.ndarray:
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


class ZxingScanner(BaseBarcodeScanner):
    """zxing-cpp scanner with quiet-zone upscaling and CLAHE fallback for foil barcodes."""

    name = "zxing"

    def __init__(self, formats: tuple = MEDICAL_FORMATS) -> None:
        self.formats = formats

    def _run(
        self,
        img: np.ndarray,
        *,
        formats: tuple | None,
        try_downscale: bool = False,
        try_denoise: bool = False,
    ) -> list[Barcode]:
        kwargs = {
            "try_rotate": True,
            "try_invert": True,
            "try_downscale": try_downscale,
            "try_denoise": try_denoise,
            "text_mode": zxingcpp.TextMode.Plain,
        }
        if formats:
            kwargs["formats"] = formats

        raw = zxingcpp.read_barcodes(img, **kwargs)
        return [
            Barcode(
                text=b.text,
                raw_bytes=(
                    bytes(b.bytes)
                    if b.bytes
                    else b.text.encode("latin-1", errors="replace")
                ),
                format=str(b.format),
                position=str(b.position),
            )
            for b in raw
            if b.valid
        ]

    def _extract_from_array(self, gray: np.ndarray) -> list[Barcode]:
        h, w = gray.shape[:2]
        scale = 4.0 if min(h, w) < 220 else 2.0
        enlarged = _prep(gray, scale=scale)

        # Fast path: original + 90° rotated crop
        for variant in (enlarged, cv2.rotate(enlarged, cv2.ROTATE_90_CLOCKWISE)):
            hits = self._run(variant, formats=self.formats, try_downscale=False)
            if hits:
                return hits

        # Glare/DataBar path: CLAHE + 4x upscale + all 4 rotations, all formats
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
        clahe_up = _prep(clahe, scale=4.0)
        rotations = (
            clahe_up,
            cv2.rotate(clahe_up, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(clahe_up, cv2.ROTATE_180),
            cv2.rotate(clahe_up, cv2.ROTATE_90_COUNTERCLOCKWISE),
        )
        for variant in rotations:
            hits = self._run(variant, formats=None, try_downscale=False)
            if hits:
                return hits

        return self._run(gray, formats=self.formats, try_downscale=True)