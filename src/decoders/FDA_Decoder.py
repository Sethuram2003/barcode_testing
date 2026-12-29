from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

from src.decoders.base import BaseProductDecoder
from src.models import Barcode, ProductOverview

NDC_URL = "https://api.fda.gov/drug/ndc.json"
RECALL_URL = "https://api.fda.gov/drug/enforcement.json"
RXNORM_URL = "https://rxnav.nlm.nih.gov/REST/ndcproperties.json"


def _ndc_candidates(gtin14: str) -> list[str]:
    if len(gtin14) != 14 or gtin14[1:3] != "03":
        return []
    core = gtin14[3:13]
    return [
        f"{core[:4]}-{core[4:8]}-{core[8:]}",
        f"{core[:5]}-{core[5:8]}-{core[8:]}",
        f"{core[:5]}-{core[5:9]}-{core[9:]}",
    ]


def _fmt_date(val: str | None) -> str:
    if val and len(val) == 8 and val.isdigit():
        return f"{val[:4]}-{val[4:6]}-{val[6:]}"
    return val or "N/A"


class OpenFdaDrugDecoder(BaseProductDecoder):
    """Look up US prescription & OTC drugs via openFDA + RxNorm."""

    name = "openfda"

    def __init__(self, api_key: str | None = None, user_agent: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else (os.getenv("OPENFDA_API_KEY") or None)
        self.user_agent = user_agent or os.getenv(
            "BARCODE_USER_AGENT", "BarcodeInfoFetcher/0.1 (contact@example.com)"
        )

    def supports(self, barcode: Barcode, gtin14: str) -> bool:
        return len(gtin14) == 14 and gtin14[1:3] == "03"

    def _params(self, search: str, limit: int = 1) -> dict[str, str | int]:
        params: dict[str, str | int] = {"search": search, "limit": limit}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _get_json(self, url: str, params: dict | None = None) -> dict | None:
        full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        req = urllib.request.Request(full_url, headers={"User-Agent": self.user_agent})
        host = urllib.parse.urlsplit(url).netloc
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise RuntimeError(f"HTTP {exc.code} from {host}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"{exc} ({host})") from exc

    def _get_rxnorm(self, pkg_ndc: str) -> dict[str, str]:
        try:
            data = self._get_json(RXNORM_URL, {"id": pkg_ndc})
        except RuntimeError:
            return {}
        props = ((data or {}).get("ndcPropertyList") or {}).get("ndcProperty") or []
        info: dict[str, str] = {}
        for prop in props:
            for item in (prop.get("propertyConceptList") or {}).get("propertyConcept") or []:
                name, value = item.get("propName"), item.get("propValue")
                if name and value is not None:
                    info.setdefault(name, value)
        return info

    def _get_recall_status(self, product_ndc: str | None, pkg_ndc: str) -> str:
        query = (
            f'openfda.product_ndc:"{product_ndc}"'
            if product_ndc
            else f'openfda.package_ndc:"{pkg_ndc}"'
        )
        try:
            data = self._get_json(RECALL_URL, self._params(query, limit=5))
        except RuntimeError:
            return "Unavailable"
        count = len((data or {}).get("results") or [])
        return "None found" if count == 0 else f"{count} record(s)"

    def _lookup(self, barcode: Barcode, gtin14: str) -> ProductOverview | None:
        for pkg_ndc in _ndc_candidates(gtin14):
            res = self._get_json(NDC_URL, self._params(f'packaging.package_ndc:"{pkg_ndc}"'))
            results = (res or {}).get("results") or []
            if not results:
                continue

            ndc = results[0]
            rx = self._get_rxnorm(pkg_ndc)
            recalls = self._get_recall_status(ndc.get("product_ndc"), pkg_ndc)
            matched_pkg = next(
                (
                    p.get("description") or ""
                    for p in (ndc.get("packaging") or [])
                    if p.get("package_ndc") == pkg_ndc
                ),
                "",
            )
            ingredients = ", ".join(
                f"{i['name']} ({i['strength']})" if i.get("strength") else i["name"]
                for i in (ndc.get("active_ingredients") or [])
                if i.get("name")
            )
            routes = ", ".join(ndc.get("route") or [])
            pharm_class = ", ".join(ndc.get("pharm_class") or [])

            return ProductOverview(
                fields={
                    "Brand / Generic:": f"{ndc.get('brand_name', 'N/A')} ({ndc.get('generic_name', 'N/A')})",
                    "Active Ingredient:": ingredients,
                    "Form / Route:": f"{ndc.get('dosage_form', 'N/A')}  |  {routes or 'N/A'}",
                    "Labeler:": ndc.get("labeler_name") or "",
                    "Matched Package:": matched_pkg,
                    "Type / Category:": (
                        f"{ndc.get('product_type', 'N/A')}  |  "
                        f"{ndc.get('marketing_category', 'N/A')} ({ndc.get('application_number', 'N/A')})"
                    ),
                    "Appearance:": rx.get("COLORTEXT", ""),
                    "Status:": (
                        f"{rx.get('MARKETING_STATUS', 'UNKNOWN')} "
                        f"(Start: {_fmt_date(ndc.get('marketing_start_date'))} | "
                        f"Expires: {_fmt_date(ndc.get('listing_expiration_date'))})"
                    ),
                    "Pharm Class:": pharm_class,
                    "FDA Recalls:": recalls,
                }
            )
        return None