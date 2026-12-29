from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import Barcode, ProductOverview

class BaseProductDecoder(ABC):
    """Template for all product decoders.

    To add a new decoder:
      1. Subclass BaseProductDecoder.
      2. Set a unique `name`.
      3. Optionally override `supports()` to skip unrelated barcodes.
      4. Implement `_lookup(barcode, gtin14)` returning ProductOverview or None.
         Raise RuntimeError on network/API errors so main.py skips gracefully.
      5. Register it in `DECODERS` inside main.py.
    """

    name: str = "decoder"

    def supports(self, barcode: Barcode, gtin14: str) -> bool:
        """Override to return False when this decoder does not apply."""
        return True

    @abstractmethod
    def _lookup(self, barcode: Barcode, gtin14: str) -> ProductOverview | None:
        """Look up product details and return a ProductOverview, or None if not found."""

    def decode(self, barcode: Barcode, gtin14: str) -> ProductOverview | None:
        """Public method called by main.py (filters via supports(), then runs lookup)."""
        if not self.supports(barcode, gtin14):
            return None
        return self._lookup(barcode, gtin14)