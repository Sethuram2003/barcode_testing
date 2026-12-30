from __future__ import annotations

import contextlib
import contextvars
import csv
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import zxingcpp

from src.models import Barcode
from src.scanners.base import BaseBarcodeScanner

FORMAT_NAMES: tuple[str, ...] = (
    "DataMatrix",
    "Code128",
    "EAN13",
    "UPCA",
    "EAN8",
    "UPCE",
    # Actual zxing-cpp abbreviated DataBar enum names:
    "DataBar",
    "DataBarOmni",
    "DataBarLtd",
    "DataBarStk",
    "DataBarStkOmni",
    "DataBarExp",
    "DataBarExpStk",
    # Alternate/older enum spellings (ignored automatically if absent):
    "DataBarExpanded",
    "DataBarLimited",
    "DataBarStacked",
    "DataBarExpandedStacked",
)


def resolve_formats(format_names: tuple[str, ...] = FORMAT_NAMES) -> tuple:
    seen: set[object] = set()
    resolved: list[object] = []
    for name in format_names:
        fmt = getattr(zxingcpp.BarcodeFormat, name, None)
        if fmt is not None and fmt not in seen:
            seen.add(fmt)
            resolved.append(fmt)
    return tuple(resolved)


def _get_binarizer(name: str) -> object | None:
    b_cls = getattr(zxingcpp, "Binarizer", None)
    return getattr(b_cls, name, None) if b_cls is not None else None


MEDICAL_FORMATS = resolve_formats(FORMAT_NAMES)
_GLOBAL_HIST_BINARIZER = _get_binarizer("GlobalHistogram")
_LOCAL_AVG_BINARIZER = _get_binarizer("LocalAverage")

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
    interp: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest == 0:
        return gray
    if max_side > 0 and longest * scale > max_side:
        scale = max(1.0, max_side / float(longest))
    if scale > 1.0:
        resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
    else:
        resized = gray
    return cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _div_norm(gray: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    bg = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.divide(gray, bg, scale=255)


def _contrast_stretch(gray: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(gray, (lo_p, hi_p))
    if hi - lo < 8:
        return gray
    stretched = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def _unsharp(img: np.ndarray, amount: float = 1.4, sigma: float = 1.1) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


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
    binarizer: object | None = None,
) -> tuple[list[Barcode], float]:
    kwargs: dict[str, object] = {
        "try_rotate": True,
        "try_invert": True,
        "try_downscale": try_downscale,
        "try_denoise": try_denoise,
        "text_mode": zxingcpp.TextMode.Plain,
    }
    if formats:
        kwargs["formats"] = formats
    if binarizer is not None:
        kwargs["binarizer"] = binarizer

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


def _find_horizontal_bar_strips(
    gray: np.ndarray,
    *,
    max_strips: int = 3,
) -> list[np.ndarray]:
    """Isolate 1D bar strips where bars run horizontally (vary along Y, uniform along X).

    Computes |dI/dy| on X-smoothed gray to preserve horizontal bars and |dI/dx| on raw gray
    to strongly suppress adjacent 2D composite modules and printed text.
    """
    h, w = gray.shape[:2]
    if h < 48 or w < 12:
        return []

    kx = 5 if w >= 80 else 3
    smooth_x = cv2.GaussianBlur(gray, (kx, 1), 0)
    gy = np.abs(cv2.Sobel(smooth_x, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    resp = np.maximum(0.0, gy - 0.85 * gx)
    norm_scale = float(np.percentile(gy, 98))
    if norm_scale < 12.0:
        return []
    clip_val = max(25.0, min(90.0, norm_scale * 0.65))
    resp = np.minimum(resp, clip_val) / clip_val

    win_w = max(5, min(15, (w // 40) | 1))
    win_h = max(25, min(81, (h // 6) | 1))
    energy = cv2.boxFilter(resp, cv2.CV_32F, (win_w, win_h), normalize=True)

    peak = float(energy.max())
    if peak < 0.14:
        return []

    mask = (energy >= max(0.14, peak * 0.55)).astype(np.uint8)
    close_h = max(9, min(31, (h // 16) | 1))
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, close_h)),
    )

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    for lbl in range(1, num_labels):
        x, y, bw, bh, _ = stats[lbl]
        if bh < 36 or bw < 6 or bh < bw * 1.15:
            continue
        roi_e = energy[y : y + bh, x : x + bw]
        score = float(roi_e.mean()) * float(min(bh, 400)) * float(min(bw, 48))
        candidates.append((score, (int(x), int(y), int(x + bw), int(y + bh))))

    candidates.sort(key=lambda item: item[0], reverse=True)
    strips: list[np.ndarray] = []
    for _, (x1, y1, x2, y2) in candidates[:max_strips]:
        bh = y2 - y1
        pad_y = max(20, int(bh * 0.15))
        yy1 = max(0, y1 - pad_y)
        yy2 = min(h, y2 + pad_y)

        col_start = max(0, x1 - 4)
        col_end = min(w, x2 + 4)
        col_profile = resp[yy1:yy2, col_start:col_end].mean(axis=0)
        if col_profile.size == 0:
            continue
        c_max = float(col_profile.max())
        if c_max <= 0.0:
            continue
        c_peak_rel = int(np.argmax(col_profile))
        c_thr = c_max * 0.50

        left_rel = c_peak_rel
        while left_rel > 0 and col_profile[left_rel - 1] >= c_thr:
            left_rel -= 1
        right_rel = c_peak_rel
        while right_rel + 1 < col_profile.size and col_profile[right_rel + 1] >= c_thr:
            right_rel += 1

        rx1 = col_start + left_rel
        rx2 = col_start + right_rel + 1
        if rx2 - rx1 < 10:
            cx = (rx1 + rx2) // 2
            rx1 = max(0, cx - 8)
            rx2 = min(w, cx + 8)

        if rx2 - rx1 >= 8 and yy2 - yy1 >= 36:
            strips.append(np.ascontiguousarray(gray[yy1:yy2, rx1:rx2]))
            if rx2 - rx1 > 28:
                margin = max(2, int((rx2 - rx1) * 0.12))
                if (rx2 - margin) - (rx1 + margin) >= 8:
                    strips.append(
                        np.ascontiguousarray(gray[yy1:yy2, rx1 + margin : rx2 - margin])
                    )
    return strips


def _scan_1d_strip(
    strip: np.ndarray,
    *,
    formats: tuple | None,
) -> tuple[list[Barcode], float]:
    """Decode an isolated horizontal-bar 1D strip (from composite or foil blister)."""
    total_ms = 0.0

    # 1. Proven winning path: division norm -> blur along bars (7, 1) -> stretch -> 3x -> CW90.
    norm_strip = _div_norm(strip, sigma=25.0)
    aniso_norm = _contrast_stretch(cv2.blur(norm_strip, (7, 1)))
    aniso_v = cv2.rotate(
        _prep(aniso_norm, scale=3.0, pad=64, max_side=2400, interp=cv2.INTER_CUBIC),
        cv2.ROTATE_90_CLOCKWISE,
    )
    for fmt_arg, bin_arg in (
        (formats, _LOCAL_AVG_BINARIZER),
        (None, _GLOBAL_HIST_BINARIZER),
    ):
        hits, dt = _run_zxing(
            aniso_v,
            formats=fmt_arg,
            try_downscale=False,
            binarizer=bin_arg,
        )
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    # 2. 1D median projection (eliminates mottled foil grain completely).
    prof_med = np.median(strip, axis=1).astype(np.uint8)
    proj_2d = np.repeat(_contrast_stretch(prof_med)[:, None], 160, axis=1)
    proj_v = cv2.rotate(
        _prep(proj_2d, scale=2.0, pad=64, max_side=2400, interp=cv2.INTER_LINEAR),
        cv2.ROTATE_90_CLOCKWISE,
    )
    for bin_arg in (_LOCAL_AVG_BINARIZER, _GLOBAL_HIST_BINARIZER):
        hits, dt = _run_zxing(
            proj_v,
            formats=None,
            try_downscale=False,
            binarizer=bin_arg,
        )
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    thr = float(np.percentile(proj_2d, 45))
    _, bw = cv2.threshold(proj_2d, thr, 255, cv2.THRESH_BINARY)
    bw_v = cv2.rotate(
        _prep(bw, scale=2.0, pad=64, max_side=2400, interp=cv2.INTER_NEAREST),
        cv2.ROTATE_90_CLOCKWISE,
    )
    hits, dt = _run_zxing(bw_v, formats=None, try_downscale=False)
    total_ms += dt
    return _dedupe_barcodes(hits), total_ms


def _scan_composite_1d_rescue(
    gray: np.ndarray,
    *,
    formats: tuple | None,
) -> tuple[list[Barcode], float]:
    total_ms = 0.0
    for oriented in (gray, cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)):
        for strip in _find_horizontal_bar_strips(oriented, max_strips=3):
            hits, dt = _scan_1d_strip(strip, formats=formats)
            total_ms += dt
            if hits:
                return hits, total_ms
    return [], total_ms


def scan_array_timed(
    gray: np.ndarray,
    *,
    formats: tuple = MEDICAL_FORMATS,
    clahe: cv2.CLAHE | None = None,
    max_upscale_side: int = 2000,
    extra_rotations: bool = False,
    deep: bool = False,
) -> tuple[list[Barcode], float]:
    """Decode barcodes from a grayscale crop, returning (hits, pure_zxing_ms)."""
    if gray.size == 0:
        return [], 0.0

    total_ms = 0.0
    h, w = gray.shape[:2]
    scale = 4.0 if min(h, w) < 220 else 2.0
    enlarged = _prep(gray, scale=scale, max_side=max_upscale_side)

    # Fast path (now includes DataBarLtd, DataBarOmni, DataBarStk, DataBarExp, etc.).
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

    # Glare / DataBar path: CLAHE + capped 4x upscale, all formats.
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

    # Full-format downscale check on original gray.
    hits, dt = _run_zxing(gray, formats=None, try_downscale=True)
    total_ms += dt
    if hits or not deep:
        return _dedupe_barcodes(hits), total_ms

    # Deep rescue 1 (fast & targeted): auto-isolate 1D strip from composite/foil barcodes.
    hits, dt = _scan_composite_1d_rescue(gray, formats=formats)
    total_ms += dt
    if hits:
        return hits, total_ms

    # Deep rescue 2: full-crop sharpen/denoise/binarizer fallbacks (capped at 2400 px for speed).
    deep_max_side = 0 if max_upscale_side <= 0 else max(max_upscale_side, 2400)
    deep_scale = 4.0 if min(h, w) < 260 else 3.0

    stretched_up = _prep(
        _contrast_stretch(gray),
        scale=deep_scale,
        pad=48,
        max_side=deep_max_side,
        interp=cv2.INTER_LANCZOS4,
    )
    sharp_up = _unsharp(stretched_up, amount=1.4, sigma=1.1)
    hits, dt = _run_zxing(sharp_up, formats=None, try_downscale=False)
    total_ms += dt
    if hits:
        return _dedupe_barcodes(hits), total_ms

    if _GLOBAL_HIST_BINARIZER is not None:
        hits, dt = _run_zxing(
            sharp_up,
            formats=None,
            try_downscale=False,
            binarizer=_GLOBAL_HIST_BINARIZER,
        )
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    clahe_sharp_up = _unsharp(
        _prep(
            clahe_img,
            scale=deep_scale,
            pad=48,
            max_side=deep_max_side,
            interp=cv2.INTER_LANCZOS4,
        ),
        amount=1.4,
        sigma=1.1,
    )
    hits, dt = _run_zxing(
        clahe_sharp_up,
        formats=None,
        try_downscale=False,
        try_denoise=True,
    )
    total_ms += dt
    if hits:
        return _dedupe_barcodes(hits), total_ms

    block_size = 51 if deep_scale >= 4.0 else 31
    if min(clahe_sharp_up.shape[:2]) >= block_size:
        adapt = cv2.adaptiveThreshold(
            clahe_sharp_up,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            8,
        )
        hits, dt = _run_zxing(adapt, formats=None, try_downscale=False)
        total_ms += dt
        if hits:
            return _dedupe_barcodes(hits), total_ms

    _, otsu = cv2.threshold(sharp_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hits, dt = _run_zxing(otsu, formats=None, try_downscale=False)
    total_ms += dt
    return _dedupe_barcodes(hits), total_ms


class ZxingScanner(BaseBarcodeScanner):
    """zxing-cpp scanner logging item_number, barcode, and pure scan_time_ms to CSV."""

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

    def _extract_from_array(self, gray: np.ndarray, *, deep: bool = False) -> list[Barcode]:
        hits, elapsed_ms = scan_array_timed(
            gray,
            formats=self.formats,
            max_upscale_side=self.max_upscale_side,
            extra_rotations=self.extra_rotations,
            deep=deep,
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
        deep: bool = False,
    ) -> list[Barcode]:
        ctx_item, _ = getattr(self._local, "ctx", ("unknown", ""))
        resolved_item = str(item_number) if item_number is not None else ctx_item

        acc: list[float] = []
        token = _ZXING_TIME_MS.set(acc)
        try:
            hits = self._dedupe(self._extract_from_array(gray, deep=deep))
        finally:
            _ZXING_TIME_MS.reset(token)

        self._append_hit_csv(
            item_number=resolved_item,
            barcode=hits[0].text if hits else "",
            scan_time_ms=sum(acc),
        )
        return hits