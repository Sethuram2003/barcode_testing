from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from src.models import Barcode


class BaseBarcodeScanner(ABC):
    name: str = "scanner"

    @abstractmethod
    def _extract_from_array(self, gray: np.ndarray) -> list[Barcode]:
        """Run the scanning library on a grayscale NumPy image."""

    def _dedupe(self, barcodes: list[Barcode]) -> list[Barcode]:
        seen: set[tuple[str, str]] = set()
        unique: list[Barcode] = []
        for barcode in barcodes:
            key = (barcode.text, barcode.position)
            if key not in seen:
                seen.add(key)
                unique.append(barcode)
        return unique

    def scan_array(self, gray: np.ndarray) -> list[Barcode]:
        """Scan an in-memory grayscale crop returned by a cropper."""
        return self._dedupe(self._extract_from_array(gray))

    def scan(self, image_path: Path) -> list[Barcode]:
        """Scan a full image file directly."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Could not find '{image_path}'")
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not decode image '{image_path}'")
        return self.scan_array(gray)