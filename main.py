from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import cv2
import numpy as np

from src.croppers import BaseBarcodeCropper, YoloCropper
from src.decoders import BaseProductDecoder, OpenFdaDrugDecoder
from src.models import Barcode, ProductOverview
from src.scanners import BaseBarcodeScanner, ZxingScanner
from src.scanners.zxing_scanner import (
    CSV_COLUMNS,
    FORMAT_NAMES,
    resolve_formats,
    scan_array_timed,
)

try:
    import biip
except ImportError:
    biip = None

ROOT = Path(__file__).resolve().parent
DATA_DIR = "/media/medsort-training/f82f0d2f-ed62-46f5-bbd8-70cf95ddb1b9/Downloads/dataset"
CROPS_DIR = "/media/medsort-training/f82f0d2f-ed62-46f5-bbd8-70cf95ddb1b9/Downloads/saved_crops"
SCAN_CSV = ROOT / "scan_results.csv"
RESULTS_JSONL = ROOT / "results.jsonl"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_FORMAT_RANK = {
    "DataMatrix": 5,
    "Code128": 4,
    "Code-128": 4,
    "DataBar": 4,
    "DataBar-Expanded": 4,
    "DataBarExpanded": 4,
    "DataBar-Limited": 4,
    "DataBarLimited": 4,
    "DataBar-Stacked": 4,
    "DataBarStacked": 4,
    "DataBarExpandedStacked": 4,
    "EAN-13": 3,
    "EAN13": 3,
    "UPC-A": 2,
    "UPCA": 2,
    "EAN-8": 1,
    "EAN8": 1,
    "UPC-E": 1,
    "UPCE": 1,
}

_WORKER_STATE: dict[str, object] = {}


def load_env(env_path: Path = ROOT / ".env") -> None:
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def create_cropper(name: str, *, device: str, half: bool) -> BaseBarcodeCropper | None:
    key = name.strip().lower()
    if key in ("", "none"):
        return None
    if key == YoloCropper.name.lower():
        return YoloCropper(device=device, half=half)
    raise ValueError(f"Unknown cropper '{name}'. Options: none, {YoloCropper.name.lower()}")


def create_scanner(
    name: str,
    *,
    log_csv_path: Path = SCAN_CSV,
    max_upscale_side: int = 2000,
    extra_rotations: bool = False,
) -> BaseBarcodeScanner:
    key = name.strip().lower()
    if key == ZxingScanner.name.lower():
        return ZxingScanner(
            log_csv_path=log_csv_path,
            max_upscale_side=max_upscale_side,
            extra_rotations=extra_rotations,
        )
    raise ValueError(f"Unknown scanner '{name}'. Options: {ZxingScanner.name.lower()}")


def create_decoders(
    names: list[str],
    *,
    api_rps: float,
    fetch_rxnorm: bool,
    fetch_recalls: bool,
) -> list[BaseProductDecoder]:
    registry: dict[str, Callable[[], BaseProductDecoder]] = {
        OpenFdaDrugDecoder.name.lower(): lambda: OpenFdaDrugDecoder(
            api_key=os.getenv("OPENFDA_API_KEY") or None,
            max_rps=api_rps,
            fetch_rxnorm=fetch_rxnorm,
            fetch_recalls=fetch_recalls,
        ),
    }
    decoders: list[BaseProductDecoder] = []
    for name in names:
        key = name.strip().lower()
        if not key:
            continue
        if key not in registry:
            raise ValueError(f"Unknown decoder '{name}'. Options: {', '.join(registry)}")
        decoders.append(registry[key]())
    return decoders


def to_gtin14(text: str, raw_bytes: bytes) -> str | None:
    if biip is not None:
        try:
            parsed = biip.parse(raw_bytes.decode("latin-1", errors="replace"))
            if parsed.gtin:
                return parsed.gtin.as_gtin_14()
            if parsed.gs1_message:
                el = next(
                    (e for e in parsed.gs1_message.element_strings if e.ai.ai == "01"),
                    None,
                )
                if el:
                    return str(el.value).zfill(14)
        except Exception:
            pass

    cleaned = text.strip()
    match = re.search(r"\(01\)(\d{8,14})", cleaned)
    if match:
        return match.group(1).zfill(14)

    digits = re.sub(r"[()]", "", cleaned)
    if digits.isdigit():
        if len(digits) == 16 and digits.startswith("01"):
            return digits[2:]
        if len(digits) <= 14:
            return digits.zfill(14)
    return None


def _is_valid_gs1_checksum(digits: str) -> bool:
    if not digits.isdigit() or len(digits) not in (8, 12, 13, 14):
        return False
    body, check = digits[:-1], int(digits[-1])
    total = sum(int(ch) * (3 if i % 2 == 0 else 1) for i, ch in enumerate(reversed(body)))
    return (10 - (total % 10)) % 10 == check


def _select_best_index(barcodes: list[Barcode]) -> int:
    keys = [to_gtin14(b.text, b.raw_bytes) or b.text.strip() for b in barcodes]
    counts = Counter(keys)
    best_idx = 0
    best_score: tuple | None = None
    for idx, (barcode, key) in enumerate(zip(barcodes, keys)):
        digits = re.sub(r"[()]", "", barcode.text.strip())
        check_digits = (
            digits[2:] if len(digits) == 16 and digits.startswith("01") else digits
        )
        has_gs1_ai = "(01)" in barcode.text or b"\x1d" in barcode.raw_bytes
        score = (
            1 if _is_valid_gs1_checksum(check_digits) else 0,
            1 if has_gs1_ai else 0,
            counts[key],
            _FORMAT_RANK.get(barcode.format, 0),
            len(check_digits),
            -idx,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def select_single_barcode(barcodes: list[Barcode]) -> Barcode | None:
    if not barcodes:
        return None
    return barcodes[_select_best_index(barcodes)]


def _read_image_worker(img_path: Path, *, grayscale: bool) -> np.ndarray:
    if not img_path.is_file():
        raise FileNotFoundError(f"Could not find '{img_path}'")
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(str(img_path), flag)
    if img is None:
        raise ValueError(f"Could not decode image '{img_path}'")
    return img


def _init_scan_worker(
    format_names: tuple[str, ...],
    max_upscale_side: int,
    extra_rotations: bool,
) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    _WORKER_STATE["formats"] = resolve_formats(format_names)
    _WORKER_STATE["clahe"] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    _WORKER_STATE["max_upscale_side"] = max_upscale_side
    _WORKER_STATE["extra_rotations"] = extra_rotations


def _scan_crop_worker(
    gray: np.ndarray,
    save_path_str: str | None,
    deep: bool = False,
) -> tuple[list[Barcode], float, bool]:
    hits, zxing_ms = scan_array_timed(
        gray,
        formats=_WORKER_STATE["formats"],  # type: ignore[arg-type]
        clahe=_WORKER_STATE["clahe"],  # type: ignore[arg-type]
        max_upscale_side=_WORKER_STATE["max_upscale_side"],  # type: ignore[arg-type]
        extra_rotations=_WORKER_STATE["extra_rotations"],  # type: ignore[arg-type]
        deep=deep,
    )
    saved = False
    if hits and save_path_str:
        out_path = Path(save_path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        saved = bool(
            cv2.imwrite(str(out_path), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        )
    return hits, zxing_ms, saved


def _scan_crop_fallback_worker(
    scanner: BaseBarcodeScanner,
    gray: np.ndarray,
    save_path_str: str | None,
    deep: bool = False,
) -> tuple[list[Barcode], float, bool]:
    t0 = time.perf_counter()
    if isinstance(scanner, ZxingScanner):
        hits = scanner.scan_array(gray, deep=deep)
    else:
        hits = scanner.scan_array(gray)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    saved = False
    if hits and save_path_str:
        out_path = Path(save_path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        saved = bool(
            cv2.imwrite(str(out_path), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        )
    return hits, scan_ms, saved


def decode_product_checked(
    barcode: Barcode,
    gtin14: str,
    decoders: list[BaseProductDecoder],
) -> tuple[ProductOverview | None, bool]:
    had_error = False
    for decoder in decoders:
        try:
            overview = decoder.decode(barcode, gtin14)
        except RuntimeError as exc:
            had_error = True
            print(f"Warning: {decoder.name} failed for {gtin14} ({exc})", file=sys.stderr)
            continue
        if overview:
            return overview, False
    return None, had_error


def _index_dataset(data_dir: Path) -> list[tuple[str, list[Path]]]:
    items: list[tuple[str, list[Path]]] = []
    with os.scandir(data_dir) as it:
        dir_entries = sorted(
            (e for e in it if e.is_dir()),
            key=lambda e: e.name,
        )
    for entry in dir_entries:
        with os.scandir(entry.path) as sub_it:
            imgs = sorted(
                Path(f.path)
                for f in sub_it
                if f.is_file() and os.path.splitext(f.name)[1].lower() in IMAGE_EXTENSIONS
            )
        items.append((entry.name, imgs))
    return items


def print_overview(overview: ProductOverview) -> None:
    print(f"  {overview.title}")
    print("  " + "-" * 64)
    for label, value in overview.fields.items():
        if value:
            print(f"    {label:<20} {value}")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def main() -> int:
    load_env()
    cpu_count = os.cpu_count() or 4

    parser = argparse.ArgumentParser(
        description="High-throughput pipelined barcode crop, scan, and decode."
    )
    parser.add_argument("data_dir", nargs="?", default=str(DATA_DIR))
    parser.add_argument("--crops-dir", default=os.getenv("CROPS_DIR") or str(CROPS_DIR))
    parser.add_argument("--scan-csv", default=os.getenv("SCAN_CSV") or str(SCAN_CSV))
    parser.add_argument(
        "--results-jsonl",
        default=os.getenv("RESULTS_JSONL") or str(RESULTS_JSONL),
        help="Path to write full decoded results JSONL (pass '' to disable).",
    )
    parser.add_argument("--cropper", default=os.getenv("CROPPER") or "yolo")
    parser.add_argument("--scanner", default=os.getenv("SCANNER") or "zxing")
    parser.add_argument("--decoders", default=os.getenv("DECODERS") or "openfda")
    parser.add_argument("--device", default=os.getenv("DEVICE") or "auto")
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 inference on CUDA (ignored on CPU).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="GPU YOLO batch size.")
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=2,
        help="Max image batches held in RAM waiting for GPU.",
    )
    parser.add_argument(
        "--io-workers",
        type=int,
        default=min(8, max(2, cpu_count // 2)),
        help="Threads reading & decoding image files from disk.",
    )
    parser.add_argument(
        "--scan-workers",
        type=int,
        default=max(1, cpu_count - 2),
        help="Worker processes for zxing-cpp scanning & PNG saving.",
    )
    parser.add_argument(
        "--api-workers",
        type=int,
        default=8,
        help="Threads for async openFDA/RxNorm lookups.",
    )
    parser.add_argument(
        "--api-rps",
        type=float,
        default=3.5,
        help="Max openFDA requests/sec across workers (0 disables limiter).",
    )
    parser.add_argument(
        "--max-upscale-side",
        type=int,
        default=2000,
        help="Cap max dimension when upscaling large Pass 1 crops (0 disables cap).",
    )
    parser.add_argument(
        "--extra-rotations",
        action="store_true",
        help="Re-enable redundant manual rotations in Pass 1 zxing scanner.",
    )
    parser.add_argument(
        "--rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Pass 2 zoomed-tray + deep DataBar/foil rescue on missed items.",
    )
    parser.add_argument(
        "--save-crops",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save PNGs for barcode-bearing crops.",
    )
    parser.add_argument(
        "--rxnorm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch RxNorm appearance/status fields.",
    )
    parser.add_argument(
        "--recalls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch FDA recall enforcement status.",
    )
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Prevent OpenCV from spawning competing thread pools per worker.
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)

    if args.batch_size < 1:
        print("Config error: --batch-size must be >= 1", file=sys.stderr)
        return 1

    try:
        cropper = create_cropper(args.cropper, device=args.device, half=args.fp16)
        scanner = create_scanner(
            args.scanner,
            log_csv_path=Path(args.scan_csv),
            max_upscale_side=args.max_upscale_side,
            extra_rotations=args.extra_rotations,
        )
        decoders = create_decoders(
            args.decoders.split(","),
            api_rps=args.api_rps,
            fetch_rxnorm=args.rxnorm,
            fetch_recalls=args.recalls,
        )
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    data_dir = Path(args.data_dir)
    crops_dir = Path(args.crops_dir)
    scan_csv_path = Path(args.scan_csv)
    if not data_dir.is_dir():
        print(f"Error: data directory not found: '{data_dir}'", file=sys.stderr)
        return 1

    items = _index_dataset(data_dir)
    if not items:
        print(f"No item folders found in '{data_dir}'.", file=sys.stderr)
        return 1

    item_imgs_map: dict[str, list[Path]] = dict(items)
    total_items = len(items)
    total_images = sum(len(imgs) for _, imgs in items)
    save_crops = bool(args.save_crops and cropper is not None)
    verbose_output = bool(args.verbose or total_items <= 25)
    use_zxing_mp = isinstance(scanner, ZxingScanner)

    cropper_label = cropper.name if cropper else "none"
    device_label = getattr(cropper, "device", "cpu") if cropper else "cpu"
    decoder_label = ", ".join(d.name for d in decoders) if decoders else "none"
    print(
        f"Items: {total_items} ({total_images} imgs) | Cropper: {cropper_label} ({device_label}) | "
        f"Scanner: {scanner.name} ({args.scan_workers} workers) | Decoders: {decoder_label} | "
        f"Batch: {args.batch_size} | Rescue: {'on' if args.rescue else 'off'} | "
        f"IO: {args.io_workers} | API: {args.api_workers if decoders else 0}"
    )
    print("=" * 72)

    scan_csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_fh = scan_csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_fh, fieldnames=CSV_COLUMNS)
    csv_writer.writeheader()

    jsonl_fh = None
    if args.results_jsonl.strip():
        jsonl_path = Path(args.results_jsonl)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_fh = jsonl_path.open("w", encoding="utf-8")

    io_pool = ThreadPoolExecutor(max_workers=max(1, args.io_workers))
    if use_zxing_mp:
        mp_ctx = multiprocessing.get_context("spawn")
        scan_pool = ProcessPoolExecutor(
            max_workers=max(1, args.scan_workers),
            mp_context=mp_ctx,
            initializer=_init_scan_worker,
            initargs=(
                getattr(scanner, "format_names", FORMAT_NAMES),
                args.max_upscale_side,
                args.extra_rotations,
            ),
        )
    else:
        scan_pool = ThreadPoolExecutor(max_workers=max(1, args.scan_workers))
    api_pool = (
        ThreadPoolExecutor(max_workers=max(1, args.api_workers)) if decoders else None
    )

    run_t0 = time.perf_counter()

    matched = 0
    rescued_matched = 0
    completed_items = 0
    pass1_deferred = 0
    total_saved = 0
    total_crops_scanned = 0
    failed_images = 0
    csv_rows = 0
    api_cache_hits = 0
    api_dedup_hits = 0
    zxing_times: list[float] = []

    item_remaining: dict[str, int] = {}
    item_hits: dict[str, list[tuple[Barcode, str]]] = defaultdict(list)
    item_saved: dict[str, int] = defaultdict(int)
    item_scan_ms: dict[str, float] = defaultdict(float)
    img_remaining_crops: dict[int, int] = {}
    next_img_id = 0

    gtin_cache: dict[str, ProductOverview | None] = {}
    gtin_inflight: set[str] = set()
    gtin_inflight_waiters: dict[str, list[dict[str, object]]] = {}
    api_futures: dict = {}
    missed_items: list[tuple[str, list[Path]]] = []

    def emit_item_result(
        record: dict[str, object],
        overview: ProductOverview | None,
    ) -> None:
        nonlocal completed_items
        completed_items += 1

        if jsonl_fh is not None:
            payload = dict(record)
            payload["overview"] = overview.fields if overview else None
            jsonl_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if completed_items % 100 == 0:
                jsonl_fh.flush()

        if verbose_output:
            if record["status"] == "MISS":
                print(f"\n[{record['item_number']}]  MISS  |  saved crops: 0")
            else:
                tag = " [RESCUED]" if record.get("rescued") else ""
                gtin = record.get("gtin14")
                print(
                    f"\n[{record['item_number']}]{tag}  found in {record['source_image']}  |  "
                    f"barcode: {record['barcode']!r} ({record['format']})  |  "
                    f"saved crops: {record['saved_crops']}"
                )
                if overview:
                    print_overview(overview)
                elif gtin and decoders:
                    print(
                        f"  No product info found for {record['barcode']!r} (GTIN-14: {gtin})."
                    )
        elif (
            completed_items % max(1, args.progress_every) == 0
            or completed_items == total_items
        ):
            elapsed = max(1e-6, time.perf_counter() - run_t0)
            avg_z = (sum(zxing_times) / len(zxing_times)) if zxing_times else 0.0
            print(
                f"[{completed_items}/{total_items}] "
                f"matched={matched} (rescued={rescued_matched}) | "
                f"queued_rescue={len(missed_items)} | crops={total_crops_scanned} | "
                f"saved={total_saved} | avg zxing={avg_z:.2f} ms/item | "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    def finalize_item(item_name: str, *, rescued: bool = False) -> None:
        nonlocal matched, rescued_matched, api_cache_hits, api_dedup_hits, csv_rows
        item_remaining.pop(item_name, None)
        hits_with_src = item_hits.pop(item_name, [])
        saved_count = item_saved.pop(item_name, 0)
        total_scan_ms = item_scan_ms.pop(item_name, 0.0)
        zxing_times.append(total_scan_ms)

        if not hits_with_src:
            csv_writer.writerow(
                {
                    "item_number": item_name,
                    "barcode": "",
                    "scan_time_ms": round(total_scan_ms, 3),
                }
            )
            csv_rows += 1
            if csv_rows % 100 == 0:
                csv_fh.flush()
            emit_item_result(
                {
                    "item_number": item_name,
                    "status": "MISS",
                    "rescued": False,
                    "source_image": None,
                    "barcode": None,
                    "format": None,
                    "gtin14": None,
                    "saved_crops": 0,
                },
                None,
            )
            return

        barcodes = [b for b, _ in hits_with_src]
        best_idx = _select_best_index(barcodes)
        best_barcode, best_source = hits_with_src[best_idx]
        matched += 1
        if rescued:
            rescued_matched += 1

        csv_writer.writerow(
            {
                "item_number": item_name,
                "barcode": best_barcode.text,
                "scan_time_ms": round(total_scan_ms, 3),
            }
        )
        csv_rows += 1
        if csv_rows % 100 == 0:
            csv_fh.flush()

        gtin14 = to_gtin14(best_barcode.text, best_barcode.raw_bytes)
        record: dict[str, object] = {
            "item_number": item_name,
            "status": "HIT",
            "rescued": rescued,
            "source_image": best_source,
            "barcode": best_barcode.text,
            "format": best_barcode.format,
            "gtin14": gtin14,
            "saved_crops": saved_count,
        }

        if not gtin14 or api_pool is None:
            emit_item_result(record, None)
            return
        if gtin14 in gtin_cache:
            api_cache_hits += 1
            emit_item_result(record, gtin_cache[gtin14])
            return
        if gtin14 in gtin_inflight:
            api_dedup_hits += 1
            gtin_inflight_waiters[gtin14].append(record)
            return

        gtin_inflight.add(gtin14)
        gtin_inflight_waiters[gtin14] = [record]
        fut = api_pool.submit(decode_product_checked, best_barcode, gtin14, decoders)
        api_futures[fut] = gtin14

    def complete_item_stage(item_name: str, *, rescue_pass: bool) -> None:
        nonlocal pass1_deferred
        if not rescue_pass and args.rescue and not item_hits.get(item_name):
            imgs = item_imgs_map.get(item_name, [])
            if imgs:
                item_remaining.pop(item_name, None)
                item_hits.pop(item_name, None)
                missed_items.append((item_name, imgs))
                pass1_deferred += 1
                if not verbose_output and pass1_deferred % max(1, args.progress_every) == 0:
                    print(
                        f"  ...deferred {pass1_deferred} missed item(s) to Pass 2 rescue",
                        flush=True,
                    )
                return
        finalize_item(item_name, rescued=rescue_pass)

    def drain_api_futures() -> bool:
        progressed = False
        for f in [f for f in api_futures if f.done()]:
            gtin14 = api_futures.pop(f)
            progressed = True
            try:
                overview, had_error = f.result()
            except Exception as exc:
                print(
                    f"Warning: lookup failed for {gtin14} ({exc})", file=sys.stderr
                )
                overview, had_error = None, True
            gtin_inflight.discard(gtin14)
            if not had_error:
                gtin_cache[gtin14] = overview
            for record in gtin_inflight_waiters.pop(gtin14, []):
                emit_item_result(record, overview)
        return progressed

    def run_stage(stage_items: list[tuple[str, list[Path]]], *, rescue_pass: bool) -> None:
        nonlocal next_img_id, total_crops_scanned, total_saved, failed_images

        stage_batch_size = (
            max(1, args.batch_size // 2) if rescue_pass else args.batch_size
        )
        read_window = max(
            stage_batch_size, stage_batch_size * max(1, args.prefetch_batches)
        )
        max_in_flight_scans = max(args.scan_workers * 4, stage_batch_size * 2)

        crop_fn = (
            None
            if cropper is None
            else (
                getattr(cropper, "crop_rescue_batch", cropper.crop_batch)
                if rescue_pass
                else cropper.crop_batch
            )
        )

        def decrement_item(item_name: str) -> None:
            item_remaining[item_name] -= 1
            if item_remaining[item_name] == 0:
                complete_item_stage(item_name, rescue_pass=rescue_pass)

        def image_generator():
            for item_name, imgs in stage_items:
                if not imgs:
                    finalize_item(item_name, rescued=False)
                    continue
                item_remaining[item_name] = len(imgs)
                for img_path in imgs:
                    yield item_name, img_path

        read_futures: dict = {}
        scan_futures: dict = {}
        pending_for_gpu: list[tuple[str, Path, np.ndarray]] = []
        image_iter = image_generator()
        all_reads_submitted = False

        while (
            not all_reads_submitted
            or read_futures
            or pending_for_gpu
            or scan_futures
        ):
            progress = False

            # 1. Prefetch image reads up to bounded RAM window.
            while (
                not all_reads_submitted
                and len(read_futures) + len(pending_for_gpu) < read_window
            ):
                try:
                    item_name, img_path = next(image_iter)
                except StopIteration:
                    all_reads_submitted = True
                    break
                fut = io_pool.submit(
                    _read_image_worker, img_path, grayscale=(cropper is None)
                )
                read_futures[fut] = (item_name, img_path)
                progress = True

            # 2. Drain completed disk reads.
            for f in [f for f in read_futures if f.done()]:
                item_name, img_path = read_futures.pop(f)
                progress = True
                try:
                    img = f.result()
                except (FileNotFoundError, ValueError, OSError) as exc:
                    print(
                        f"Warning: {item_name}/{img_path.name}: {exc}", file=sys.stderr
                    )
                    failed_images += 1
                    decrement_item(item_name)
                    continue
                pending_for_gpu.append((item_name, img_path, img))

            # 3. Drain completed zxing scans and accumulate per-item pure scan time.
            for f in [f for f in scan_futures if f.done()]:
                img_id, item_name, source_label, img_name = scan_futures.pop(f)
                progress = True
                try:
                    hits, zxing_ms, saved = f.result()
                except Exception as exc:
                    print(
                        f"Warning: {item_name}/{source_label}: {exc}", file=sys.stderr
                    )
                    hits, zxing_ms, saved = [], 0.0, False
                item_scan_ms[item_name] += zxing_ms
                if saved:
                    total_saved += 1
                    item_saved[item_name] += 1
                if hits:
                    item_hits[item_name].extend((b, img_name) for b in hits)
                img_remaining_crops[img_id] -= 1
                if img_remaining_crops[img_id] == 0:
                    del img_remaining_crops[img_id]
                    decrement_item(item_name)

            # 4. Keep draining completed API lookups concurrently.
            if drain_api_futures():
                progress = True

            # 5. Dispatch one batched GPU crop call when ready.
            ready_for_gpu = len(pending_for_gpu) >= stage_batch_size or (
                all_reads_submitted and not read_futures and bool(pending_for_gpu)
            )
            if ready_for_gpu and len(scan_futures) < max_in_flight_scans:
                take = min(stage_batch_size, len(pending_for_gpu))
                batch_meta = pending_for_gpu[:take]
                del pending_for_gpu[:take]
                batch_imgs = [entry[2] for entry in batch_meta]
                batch_crops = (
                    [[img] for img in batch_imgs]
                    if crop_fn is None
                    else crop_fn(batch_imgs)
                )
                del batch_imgs

                for (item_name, img_path, _), crops in zip(batch_meta, batch_crops):
                    if not crops:
                        decrement_item(item_name)
                        continue
                    img_id = next_img_id
                    next_img_id += 1
                    img_remaining_crops[img_id] = len(crops)
                    for idx, crop in enumerate(crops):
                        total_crops_scanned += 1
                        if cropper is None:
                            source_label = (
                                f"{img_path.stem}_rescue"
                                if rescue_pass
                                else img_path.stem
                            )
                            save_path_str = None
                        else:
                            tag = "rescue" if rescue_pass else "crop"
                            source_label = f"{img_path.stem}_{tag}_{idx:02d}"
                            save_path_str = (
                                str(crops_dir / item_name / f"{source_label}.png")
                                if save_crops
                                else None
                            )
                        if use_zxing_mp:
                            fut = scan_pool.submit(
                                _scan_crop_worker, crop, save_path_str, rescue_pass
                            )
                        else:
                            fut = scan_pool.submit(
                                _scan_crop_fallback_worker,
                                scanner,
                                crop,
                                save_path_str,
                                rescue_pass,
                            )
                        scan_futures[fut] = (
                            img_id,
                            item_name,
                            source_label,
                            img_path.name,
                        )
                del batch_meta, batch_crops
                progress = True

            # 6. Block cleanly only when nothing can run right now.
            if not progress:
                wait_set = set(read_futures) | set(scan_futures) | set(api_futures)
                if wait_set:
                    wait(wait_set, return_when=FIRST_COMPLETED)

    try:
        # Pass 1: fast full-dataset scan across all items.
        run_stage(items, rescue_pass=False)

        # Pass 2: zoomed-tray + deep foil/DataBar rescue only for Pass 1 misses.
        if args.rescue and missed_items:
            print(
                f"\nPass 2 rescue: retrying {len(missed_items)} missed item(s) "
                "(zoomed tray YOLO + deep DataBar/foil scan)...",
                flush=True,
            )
            run_stage(missed_items, rescue_pass=True)

        # Drain any remaining async API lookups.
        while api_futures:
            wait(set(api_futures), return_when=FIRST_COMPLETED)
            drain_api_futures()
    finally:
        io_pool.shutdown(wait=True)
        scan_pool.shutdown(wait=True)
        if api_pool is not None:
            api_pool.shutdown(wait=True)
        for decoder in decoders:
            close_fn = getattr(decoder, "close", None)
            if callable(close_fn):
                close_fn()
        csv_fh.flush()
        csv_fh.close()
        if jsonl_fh is not None:
            jsonl_fh.flush()
            jsonl_fh.close()

    total_s = max(1e-6, time.perf_counter() - run_t0)
    zxing_times.sort()
    avg_zxing = (sum(zxing_times) / len(zxing_times)) if zxing_times else 0.0
    p50_zxing = _percentile(zxing_times, 50)
    p95_zxing = _percentile(zxing_times, 95)

    print("\n" + "=" * 72)
    print(
        f"Matched: {matched}/{total_items} (rescued in Pass 2: {rescued_matched}) | "
        f"Failed imgs: {failed_images} | Crops scanned: {total_crops_scanned} | "
        f"Saved crops: {total_saved}"
    )
    print(
        f"Wall time: {total_s:.2f} s ({total_items / total_s:.2f} items/s, "
        f"{total_images / total_s:.2f} imgs/s) | CSV rows: {csv_rows}"
    )
    print(
        f"zxing-cpp item scan ms — avg: {avg_zxing:.2f} | p50: {p50_zxing:.2f} | "
        f"p95: {p95_zxing:.2f} | API cache hits: {api_cache_hits} | deduped: {api_dedup_hits}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())