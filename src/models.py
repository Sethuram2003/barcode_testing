from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class Barcode:
    text: str
    raw_bytes: bytes
    format: str
    position: str

@dataclass(frozen=True)
class ProductOverview:
    fields: dict[str, str]
    title: str = "PRODUCT OVERVIEW"