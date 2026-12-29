from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2

from src.croppers import BaseBarcodeCropper, YoloCropper
from src.decoders import BaseProductDecoder, OpenFdaDrugDecoder
from src.models import Barcode, ProductOverview
from src.scanners import BaseBarcodeScanner, ZxingScanner

try:
    import biip
except ImportError:
    biip = None

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CROPS_DIR = ROOT / "saved_crops"
SCAN_CSV = ROOT / "scan_results.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_FORMAT_RANK = {
    "DataMatrix": 5,
    "Code128": 4,
    "Code-128": 4,
    "EAN-13": 3,
    "EAN13": 3,
    "UPC-A": 2,
    "UPCA": 2,
    "EAN-8": 1,
    "EAN8": 1,
    "UPC-E": 1,
    "UPCE": 1,
}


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


CROPPERS: dict[str, Callable[[], BaseBarcodeCropper]] = {
    YoloCropper.name.lower(): YoloCropper,
}

SCANNERS: dict[str, Callable[[Path], BaseBarcodeScanner]] = {
    ZxingScanner.name.lower(): lambda csv_path: ZxingScanner(log_csv_path=csv_path),
}

DECODERS: dict[str, Callable[[], BaseProductDecoder]] = {
    OpenFdaDrugDecoder.name.lower(): lambda: OpenFdaDrugDecoder(
        api_key=os.getenv("OPENFDA_API_KEY") or None
    ),
}


def create_cropper(name: str) -> BaseBarcodeCropper | None:
    key = name.strip().lower()
    if key in ("", "none"):
        return None
    if key not in CROPPERS:
        raise ValueError(f"Unknown cropper '{name}'. Options: none, {', '.join(CROPPERS)}")
    return CROPPERS[key]()


def create_scanner(name: str, *, log_csv_path: Path = SCAN_CSV) -> BaseBarcodeScanner:
    key = name.strip().lower()
    if key not in SCANNERS:
        raise ValueError(f"Unknown scanner '{name}'. Options: {', '.join(SCANNERS)}")
    return SCANNERS[key](log_csv_path)


def create_decoders(names: list[str]) -> list[BaseProductDecoder]:
    decoders: list[BaseProductDecoder] = []
    for name in names:
        key = name.strip().lower()
        if not key:
            continue
        if key not in DECODERS:
            raise ValueError(f"Unknown decoder '{name}'. Options: {', '.join(DECODERS)}")
        decoders.append(DECODERS[key]())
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
    return digits.zfill(14) if digits.isdigit() and len(digits) <= 14 else None


def _is_valid_gs1_checksum(digits: str) -> bool:
    if not digits.isdigit() or len(digits) not in (8, 12, 13, 14):
        return False
    body, check = digits[:-1], int(digits[-1])
    total = sum(int(ch) * (3 if i % 2 == 0 else 1) for i, ch in enumerate(reversed(body)))
    return (10 - (total % 10)) % 10 == check


def select_single_barcode(barcodes: list[Barcode]) -> Barcode | None:
    if not barcodes:
        return None
    keys = [to_gtin14(b.text, b.raw_bytes) or b.text.strip() for b in barcodes]
    counts = Counter(keys)
    best_idx = 0
    best_score: tuple | None = None
    for idx, (barcode, key) in enumerate(zip(barcodes, keys)):
        digits = re.sub(r"[()]", "", barcode.text.strip())
        has_gs1_ai = "(01)" in barcode.text or b"\x1d" in barcode.raw_bytes
        score = (
            1 if _is_valid_gs1_checksum(digits) else 0,
            1 if has_gs1_ai else 0,
            counts[key],
            _FORMAT_RANK.get(barcode.format, 0),
            len(digits),
            -idx,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_idx = idx
    return barcodes[best_idx]


def _save_valid_crop(
    crops_dir: Path,
    item_name: str,
    label_stem: str,
    crop_idx: int,
    crop: object,
) -> Path:
    out_dir = crops_dir / item_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{label_stem}_crop_{crop_idx:02d}.png"
    cv2.imwrite(str(out_path), crop)
    return out_path


def _scan_crop_with_context(
    scanner: BaseBarcodeScanner,
    crop: object,
    *,
    item_number: str,
    source_label: str,
) -> list[Barcode]:
    if isinstance(scanner, ZxingScanner):
        return scanner.scan_array(
            crop,
            item_number=item_number,
            source_label=source_label,
        )
    return scanner.scan_array(crop)


def _process_one_image(
    img_path: Path,
    cropper: BaseBarcodeCropper | None,
    scanner: BaseBarcodeScanner,
    crops_dir: Path,
) -> tuple[list[Barcode], list[Path]]:
    saved_paths: list[Path] = []
    item_name = img_path.parent.name

    if cropper is None:
        if not img_path.is_file():
            raise FileNotFoundError(f"Could not find '{img_path}'")
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Could not decode image '{img_path}'")
        hits = _scan_crop_with_context(
            scanner,
            gray,
            item_number=item_name,
            source_label=img_path.stem,
        )
        return hits, saved_paths

    crops = cropper.crop(img_path)
    hits: list[Barcode] = []
    for idx, crop in enumerate(crops):
        label = f"{img_path.stem}_crop_{idx:02d}"
        crop_hits = _scan_crop_with_context(
            scanner,
            crop,
            item_number=item_name,
            source_label=label,
        )
        if crop_hits:
            hits.extend(crop_hits)
            saved_paths.append(
                _save_valid_crop(
                    crops_dir,
                    item_name,
                    img_path.stem,
                    idx,
                    crop,
                )
            )
    return hits, saved_paths


def scan_item_parallel(
    cropper: BaseBarcodeCropper | None,
    scanner: BaseBarcodeScanner,
    item_dir: Path,
    crops_dir: Path,
) -> tuple[Barcode | None, str | None, list[Path]]:
    images = sorted(
        p
        for p in item_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        return None, None, []

    all_hits: list[Barcode] = []
    all_saved: list[Path] = []
    first_source: str | None = None

    with ThreadPoolExecutor(max_workers=min(len(images), 8)) as pool:
        futures = {
            pool.submit(_process_one_image, img, cropper, scanner, crops_dir): img
            for img in images
        }
        for future in as_completed(futures):
            img = futures[future]
            try:
                hits, saved = future.result()
            except (FileNotFoundError, ValueError) as exc:
                print(f"Warning: {item_dir.name}/{img.name}: {exc}", file=sys.stderr)
                continue
            if hits:
                if first_source is None:
                    first_source = img.name
                all_hits.extend(hits)
                all_saved.extend(saved)

    return select_single_barcode(all_hits), first_source, all_saved


def decode_product(
    barcode: Barcode,
    gtin14: str,
    decoders: list[BaseProductDecoder],
) -> ProductOverview | None:
    for decoder in decoders:
        try:
            overview = decoder.decode(barcode, gtin14)
        except RuntimeError as exc:
            print(f"Warning: {decoder.name} failed ({exc})", file=sys.stderr)
            continue
        if overview:
            return overview
    return None


def print_overview(overview: ProductOverview) -> None:
    print(f"  {overview.title}")
    print("  " + "-" * 64)
    for label, value in overview.fields.items():
        if value:
            print(f"    {label:<20} {value}")


def main() -> int:
    load_env()

    parser = argparse.ArgumentParser(
        description="Crop all orientations, save only barcode-bearing crops, and decode."
    )
    parser.add_argument("data_dir", nargs="?", default=str(DATA_DIR))
    parser.add_argument("--crops-dir", default=os.getenv("CROPS_DIR") or str(CROPS_DIR))
    parser.add_argument("--scan-csv", default=os.getenv("SCAN_CSV") or str(SCAN_CSV))
    parser.add_argument("--cropper", default=os.getenv("CROPPER") or "yolo")
    parser.add_argument("--scanner", default=os.getenv("SCANNER") or "zxing")
    parser.add_argument("--decoders", default=os.getenv("DECODERS") or "openfda")
    args = parser.parse_args()

    try:
        cropper = create_cropper(args.cropper)
        scanner = create_scanner(args.scanner, log_csv_path=Path(args.scan_csv))
        decoders = create_decoders(args.decoders.split(","))
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    data_dir = Path(args.data_dir)
    crops_dir = Path(args.crops_dir)
    if not data_dir.is_dir():
        print(f"Error: data directory not found: '{data_dir}'", file=sys.stderr)
        return 1

    item_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not item_dirs:
        print(f"No item folders found in '{data_dir}'.", file=sys.stderr)
        return 1

    cropper_label = cropper.name if cropper else "none"
    print(
        f"Cropper: {cropper_label} | Scanner: {scanner.name} | "
        f"Decoders: {', '.join(d.name for d in decoders)} | Crops dir: {crops_dir}"
    )
    print("=" * 72)

    matched = 0
    total_ms = 0.0
    total_saved = 0

    for item_dir in item_dirs:
        t0 = time.perf_counter()
        barcode, source_image, saved_crops = scan_item_parallel(
            cropper, scanner, item_dir, crops_dir
        )
        scan_ms = (time.perf_counter() - t0) * 1000
        total_saved += len(saved_crops)

        if barcode is None:
            total_ms += scan_ms
            print(f"\n[{item_dir.name}]  MISS  |  scan: {scan_ms:.1f} ms  |  saved crops: 0")
            continue

        matched += 1
        gtin14 = to_gtin14(barcode.text, barcode.raw_bytes)
        if not gtin14:
            total_ms += scan_ms
            print(
                f"\n[{item_dir.name}]  found in {source_image}  |  "
                f"barcode: {barcode.text!r} ({barcode.format})  |  "
                f"scan: {scan_ms:.1f} ms  |  saved crops: {len(saved_crops)}"
            )
            continue

        t1 = time.perf_counter()
        overview = decode_product(barcode, gtin14, decoders)
        lookup_ms = (time.perf_counter() - t1) * 1000
        item_ms = scan_ms + lookup_ms
        total_ms += item_ms

        print(
            f"\n[{item_dir.name}]  found in {source_image}  |  "
            f"barcode: {barcode.text!r} ({barcode.format})  |  "
            f"scan: {scan_ms:.1f} ms  |  lookup: {lookup_ms:.1f} ms  |  "
            f"total: {item_ms:.1f} ms  |  saved crops: {len(saved_crops)}"
        )
        if overview:
            print_overview(overview)
        else:
            print(f"  No product info found for {barcode.text!r} (GTIN-14: {gtin14}).")

    print("\n" + "=" * 72)
    print(
        f"Matched: {matched}/{len(item_dirs)} | Saved crops: {total_saved} | "
        f"Total: {total_ms:.1f} ms | Avg/item: {total_ms / len(item_dirs):.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())