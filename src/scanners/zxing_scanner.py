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

FORMAT_NAMES: tuple[str, ...] = ("DataMatrix", "Code128", "EAN13", "UPCA", "EAN8", "UPCE")


def resolve_formats(format_names: tuple[str, ...] = FORMAT_NAMES) -> tuple:
    return tuple(
        getattr(zxingcpp.BarcodeFormat, name)
        for name in format_names
        if hasattr(zxingcpp.BarcodeFormat, name)
    )


MEDICAL_FORMATS = resolve_formats(FORMAT_NAMES)

CSV_COLUMNS = [
    "item_number",
    "barcode",
    "scan_time_ms",
]

# Tracks cumulative zxing-cpp C++ execution time (ms) for ZxingScanner.scan_array.
_ZXING_TIME_MS: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar(
    "zxing_time_ms",
    default=None,
)


def _prep(
    gray: np.ndarray,
    scale: float,
    pad: int = 32,
    max_side: int = 2000,
) -> np.ndarray:
    h, w = gray.shape[:2]
    longest = max(h, w)
    if max_side > 0 and longest * scale > max_side:
        scale = max(1.0, max_side / float(longest))
    if scale > 1.0:
        resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        resized = gray
    return cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _dedupe_barcodes(barcodes: list[Barcode]) -> list[Barcode]:
    seen: set[tuple[str, str]] = set()
    unique: list[Barcode] = []
    for barcode in barcodes:
        key = (barcode.text, barcode.position)
        if key not in seen:
            seen.add(key)
            unique.append(barcode)
    return unique


def _run_zxing(
    img: np.ndarray,
    *,
    formats: tuple | None,
    try_downscale: bool = False,
    try_denoise: bool = False,
) -> tuple[list[Barcode], float]:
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

    hits = [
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
    return hits, elapsed_ms


def scan_array_timed(
    gray: np.ndarray,
    *,
    formats: tuple = MEDICAL_FORMATS,
    clahe: cv2.CLAHE | None = None,
    max_upscale_side: int = 2000,
    extra_rotations: bool = False,
) -> tuple[list[Barcode], float]:
    """Decode barcodes from a grayscale crop, returning (hits, pure_zxing_ms)."""
    if gray.size == 0:
        return [], 0.0

    total_ms = 0.0
    h, w = gray.shape[:2]
    scale = 4.0 if min(h, w) < 220 else 2.0
    enlarged = _prep(gray, scale=scale, max_side=max_upscale_side)

    # Fast path: try_rotate=True already handles 0/90/180/270 degrees natively in C++.
    fast_variants = (
        (enlarged, cv2.rotate(enlarged, cv2.ROTATE_90_CLOCKWISE))
        if extra_rotations
        else (enlarged,)
    )
    for variant in fast_variants:
        hits, dt = _run_zxing(variant, formats=formats, try_downscale=False)
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    # Glare/DataBar path: CLAHE + capped 4x upscale, all formats.
    clahe_obj = clahe or cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    clahe_img = clahe_obj.apply(gray)
    clahe_up = _prep(clahe_img, scale=4.0, max_side=max_upscale_side)
    clahe_variants = (
        (
            clahe_up,
            cv2.rotate(clahe_up, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(clahe_up, cv2.ROTATE_180),
            cv2.rotate(clahe_up, cv2.ROTATE_90_COUNTERCLOCKWISE),
        )
        if extra_rotations
        else (clahe_up,)
    )
    for variant in clahe_variants:
        hits, dt = _run_zxing(variant, formats=None, try_downscale=False)
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    hits, dt = _run_zxing(gray, formats=formats, try_downscale=True)
    total_ms += dt
    return _dedupe_barcodes(hits), total_ms


class ZxingScanner(BaseBarcodeScanner):
    """zxing-cpp scanner logging only zxing-cpp processing time (ms) to CSV on hits."""

    name = "zxing"

    def __init__(
        self,
        formats: tuple = MEDICAL_FORMATS,
        *,
        format_names: tuple[str, ...] = FORMAT_NAMES,
        log_csv_path: str | Path = "scan_results.csv",
        max_upscale_side: int = 2000,
        extra_rotations: bool = False,
    ) -> None:
        self.formats = formats
        self.format_names = format_names
        self.log_csv_path = Path(log_csv_path)
        self.max_upscale_side = max_upscale_side
        self.extra_rotations = extra_rotations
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

    def _extract_from_array(self, gray: np.ndarray) -> list[Barcode]:
        hits, elapsed_ms = scan_array_timed(
            gray,
            formats=self.formats,
            max_upscale_side=self.max_upscale_side,
            extra_rotations=self.extra_rotations,
        )
        acc = _ZXING_TIME_MS.get()
        if acc is not None:
            acc.append(elapsed_ms)
        return hits

    def _append_hit_csv(
            self,
            *,
            item_number: str,
            barcode: str,
            scan_time_ms: float,
        ) -> None:
            row = {
                "item_number": item_number,
                "barcode": barcode,
                "scan_time_ms": round(scan_time_ms, 3),
            }
            with self._csv_lock:
                self.log_csv_path.parent.mkdir(parents=True, exist_ok=True)
                write_header = (
                    not self.log_csv_path.exists()
                    or self.log_csv_path.stat().st_size == 0
                )
                with self.log_csv_path.open("a", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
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
        ctx_item, _ = getattr(self._local, "ctx", ("unknown", ""))
        resolved_item = str(item_number) if item_number is not None else ctx_item

        acc: list[float] = []
        token = _ZXING_TIME_MS.set(acc)
        try:
            hits = super().scan_array(gray)
        finally:
            _ZXING_TIME_MS.reset(token)

        self._append_hit_csv(
            item_number=resolved_item,
            barcode=hits[0].text if hits else "",
            scan_time_ms=sum(acc),
        )
        return hits