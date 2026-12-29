from __future__ import annotations

import contextlib
import contextvars
import csv
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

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

_CSV_COLUMNS = [
    "timestamp_utc",
    "item_number",
    "source_label",
    "zxing_time_ms",
    "result",
]

# Tracks cumulative zxing-cpp C++ execution time (ms) for the active scan_array call.
_ZXING_TIME_MS: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar(
    "zxing_time_ms",
    default=None,
)


def _prep(gray: np.ndarray, scale: float, pad: int = 32) -> np.ndarray:
    resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


class ZxingScanner(BaseBarcodeScanner):
    """zxing-cpp scanner logging only zxing-cpp processing time (ms) to CSV on hits."""

    name = "zxing"

    def __init__(
        self,
        formats: tuple = MEDICAL_FORMATS,
        *,
        log_csv_path: str | Path = "scan_results.csv",
    ) -> None:
        self.formats = formats
        self.log_csv_path = Path(log_csv_path)
        self._csv_lock = threading.Lock()
        self._local = threading.local()

    @contextlib.contextmanager
    def scan_context(self, item_number: str | int, source_label: str):
        prev = getattr(self._local, "ctx", ("unknown", ""))
        self._local.ctx = (str(item_number), str(source_label))
        try:
            yield
        finally:
            self._local.ctx = prev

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

        t0 = time.perf_counter()
        raw = zxingcpp.read_barcodes(img, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        acc = _ZXING_TIME_MS.get()
        if acc is not None:
            acc.append(elapsed_ms)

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

    def _append_hit_csv(
        self,
        *,
        item_number: str,
        source_label: str,
        zxing_time_ms: float,
        result: str,
    ) -> None:
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "item_number": item_number,
            "source_label": source_label,
            "zxing_time_ms": round(zxing_time_ms, 3),
            "result": result,
        }
        with self._csv_lock:
            self.log_csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.log_csv_path.exists()
            with self.log_csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)

    def scan_array(
        self,
        gray: np.ndarray,
        *,
        item_number: str | int | None = None,
        source_label: str | None = None,
    ) -> list[Barcode]:
        ctx_item, ctx_label = getattr(self._local, "ctx", ("unknown", ""))
        resolved_item = str(item_number) if item_number is not None else ctx_item
        resolved_label = str(source_label) if source_label is not None else ctx_label

        acc: list[float] = []
        token = _ZXING_TIME_MS.set(acc)
        try:
            hits = super().scan_array(gray)
        finally:
            _ZXING_TIME_MS.reset(token)

        if hits:
            result = " | ".join(f"{b.format}:{b.text}" for b in hits)
            self._append_hit_csv(
                item_number=resolved_item,
                source_label=resolved_label,
                zxing_time_ms=sum(acc),
                result=result,
            )
        return hits