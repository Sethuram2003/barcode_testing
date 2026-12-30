from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


class BaseBarcodeCropper(ABC):
    """Template for all barcode croppers."""

    name: str = "cropper"

    @abstractmethod
    def _locate_and_crop(self, img: np.ndarray) -> list[np.ndarray]:
        """Locate candidate barcode regions in a BGR image and return grayscale crops."""

    def crop_batch(self, images: list[np.ndarray]) -> list[list[np.ndarray]]:
        """Process a batch of BGR images. Override in GPU croppers for true batching."""
        return [self._locate_and_crop(img) for img in images]

    def crop(self, image_path: Path) -> list[np.ndarray]:
        """Validate path, load BGR image, and return candidate grayscale crops."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Could not find '{image_path}'")
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not decode image '{image_path}'")
        return self._locate_and_crop(img)