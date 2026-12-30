from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.croppers.base import BaseBarcodeCropper

ROOT = Path(__file__).resolve().parents[2]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _resolve_model_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    if p.is_file():
        return p
    alt = ROOT / p
    return alt if alt.is_file() else p


class YoloCropper(BaseBarcodeCropper):
    """Batched YOLOv8s barcode cropper with false-positive filtering and tray fallback."""

    name = "yolo"

    def __init__(
        self,
        model_path: str | Path = "YOLOV8s_Barcode_Detection.pt",
        *,
        conf: float = 0.15,
        iou: float = 0.50,
        imgsz: int = 960,
        max_det: int = 32,
        pad: int = 24,
        dedupe_iou: float = 0.65,
        max_area_ratio: float = 0.45,
        fallback_on_empty: bool = True,
        device: str = "auto",
        half: bool = True,
    ) -> None:
        resolved = _resolve_model_path(model_path)
        self.model = YOLO(str(resolved))
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.pad = pad
        self.dedupe_iou = dedupe_iou
        self.max_area_ratio = max_area_ratio
        self.fallback_on_empty = fallback_on_empty
        self.device = (
            device
            if device != "auto"
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.half = bool(half and str(self.device).startswith("cuda"))
        self._predict_lock = threading.Lock()

    def _fallback_crops(self, gray: np.ndarray) -> list[np.ndarray]:
        h, w = gray.shape[:2]
        regions = (
            (0.20, 0.20, 0.88, 0.85),
            (0.45, 0.35, 0.85, 0.72),
        )
        crops: list[np.ndarray] = []
        for x1f, y1f, x2f, y2f in regions:
            x1, y1 = int(x1f * w), int(y1f * h)
            x2, y2 = int(x2f * w), int(y2f * h)
            if x2 > x1 and y2 > y1:
                crops.append(np.ascontiguousarray(gray[y1:y2, x1:x2]))
        return crops

    def _extract_crops_from_result(self, img: np.ndarray, result: object) -> list[np.ndarray]:
        h, w = img.shape[:2]
        img_area = float(h * w)

        raw_candidates: list[tuple[float, tuple[int, int, int, int]]] = []
        boxes_obj = getattr(result, "boxes", None)
        if boxes_obj is not None and len(boxes_obj) > 0:
            boxes = boxes_obj.xyxy.cpu().numpy()
            confs = boxes_obj.conf.cpu().numpy()
            for box, score in zip(boxes, confs):
                bx1 = max(0, int(np.floor(box[0])))
                by1 = max(0, int(np.floor(box[1])))
                bx2 = min(w, int(np.ceil(box[2])))
                by2 = min(h, int(np.ceil(box[3])))
                bw, bh = bx2 - bx1, by2 - by1
                if bw <= 8 or bh <= 8:
                    continue
                if (bw * bh) / img_area > self.max_area_ratio:
                    continue
                raw_candidates.append((float(score), (bx1, by1, bx2, by2)))

        raw_candidates.sort(key=lambda item: item[0], reverse=True)
        kept_raw: list[tuple[int, int, int, int]] = []
        for _, box in raw_candidates:
            if any(_iou(box, existing) >= self.dedupe_iou for existing in kept_raw):
                continue
            kept_raw.append(box)

        if not kept_raw:
            if not self.fallback_on_empty:
                return []
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return self._fallback_crops(gray)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        padded_boxes = [
            (
                max(0, x1 - self.pad),
                max(0, y1 - self.pad),
                min(w, x2 + self.pad),
                min(h, y2 + self.pad),
            )
            for x1, y1, x2, y2 in kept_raw
        ]
        padded_boxes.sort(key=lambda b: (b[1], b[0]))
        return [
            np.ascontiguousarray(gray[y1:y2, x1:x2])
            for x1, y1, x2, y2 in padded_boxes
        ]

    def crop_batch(self, images: list[np.ndarray]) -> list[list[np.ndarray]]:
        if not images:
            return []
        with self._predict_lock, torch.inference_mode():
            results = self.model.predict(
                source=images,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                max_det=self.max_det,
                device=self.device,
                half=self.half,
                verbose=False,
                stream=False,
            )
        return [
            self._extract_crops_from_result(img, res)
            for img, res in zip(images, results)
        ]

    def _locate_and_crop(self, img: np.ndarray) -> list[np.ndarray]:
        return self.crop_batch([img])[0]