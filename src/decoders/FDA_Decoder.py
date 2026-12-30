from __future__ import annotations

import gzip
import http.client
import json
import os
import threading
import time
import urllib.parse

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


class _RateLimiter:
    """Thread-safe token-bucket / interval limiter (0 disables limiting)."""

    def __init__(self, max_rps: float) -> None:
        self._interval = (1.0 / max_rps) if max_rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait_s = self._next_allowed - now
            if wait_s > 0.0:
                self._next_allowed += self._interval
            else:
                self._next_allowed = now + self._interval
                wait_s = 0.0
        if wait_s > 0.0:
            time.sleep(wait_s)


class OpenFdaDrugDecoder(BaseProductDecoder):
    """Look up US prescription & OTC drugs via openFDA + RxNorm with Keep-Alive & caching."""

    name = "openfda"

    def __init__(
        self,
        api_key: str | None = None,
        user_agent: str | None = None,
        *,
        max_rps: float = 3.5,
        timeout: float = 8.0,
        max_retries: int = 3,
        fetch_rxnorm: bool = True,
        fetch_recalls: bool = True,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else (os.getenv("OPENFDA_API_KEY") or None)
        )
        self.user_agent = user_agent or os.getenv(
            "BARCODE_USER_AGENT", "BarcodeInfoFetcher/0.2 (contact@example.com)"
        )
        self.timeout = timeout
        self.max_retries = max_retries
        self.fetch_rxnorm = fetch_rxnorm
        self.fetch_recalls = fetch_recalls

        self._fda_limiter = _RateLimiter(max_rps)
        self._rxnorm_limiter = _RateLimiter(max_rps * 2.0 if max_rps > 0 else 0.0)

        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._all_conns: set[http.client.HTTPSConnection] = set()

        self._cache_lock = threading.Lock()
        self._ndc_cache: dict[str, tuple[dict, str, str] | None] = {}
        self._rx_cache: dict[str, dict[str, str]] = {}
        self._recall_cache: dict[str, str] = {}

    def supports(self, barcode: Barcode, gtin14: str) -> bool:
        return len(gtin14) == 14 and gtin14[1:3] == "03"

    def _params(self, search: str, limit: int = 1) -> dict[str, str | int]:
        params: dict[str, str | int] = {"search": search, "limit": limit}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _get_conn(self, host: str) -> http.client.HTTPSConnection:
        conns: dict[str, http.client.HTTPSConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        conn = conns.get(host)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=self.timeout)
            conns[host] = conn
            with self._conn_lock:
                self._all_conns.add(conn)
        return conn

    def _drop_conn(self, host: str) -> None:
        conns: dict[str, http.client.HTTPSConnection] | None = getattr(
            self._local, "conns", None
        )
        if not conns:
            return
        conn = conns.pop(host, None)
        if conn is not None:
            with self._conn_lock:
                self._all_conns.discard(conn)
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._conn_lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def _get_json(self, url: str, params: dict | None = None) -> dict | None:
        parts = urllib.parse.urlsplit(url)
        host = parts.netloc
        path = f"{parts.path}?{urllib.parse.urlencode(params)}" if params else parts.path
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }
        limiter = self._fda_limiter if "api.fda.gov" in host else self._rxnorm_limiter

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            limiter.acquire()
            try:
                conn = self._get_conn(host)
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                raw = resp.read()  # Always drain body to keep socket reusable.
                encoding = (resp.getheader("Content-Encoding") or "").lower()
                retry_after = resp.getheader("Retry-After")

                if status == 404:
                    return None
                if status == 429 or status in (500, 502, 503, 504):
                    if attempt < self.max_retries:
                        delay = 0.5 * (2**attempt)
                        if retry_after:
                            try:
                                delay = max(delay, min(float(retry_after), 15.0))
                            except ValueError:
                                pass
                        time.sleep(delay)
                        continue
                    raise RuntimeError(f"HTTP {status} from {host}")
                if status >= 400:
                    raise RuntimeError(f"HTTP {status} from {host}")

                if encoding == "gzip" and raw:
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
            except (
                http.client.HTTPException,
                OSError,
                TimeoutError,
            ) as exc:
                self._drop_conn(host)
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.25 * (2**attempt))
                    continue
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{exc} ({host})") from exc

        raise RuntimeError(f"{last_exc} ({host})")

    def _get_rxnorm(self, pkg_ndc: str) -> dict[str, str]:
        if not self.fetch_rxnorm:
            return {}
        with self._cache_lock:
            if pkg_ndc in self._rx_cache:
                return self._rx_cache[pkg_ndc]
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
        with self._cache_lock:
            self._rx_cache[pkg_ndc] = info
        return info

    def _get_recall_status(self, product_ndc: str | None, pkg_ndc: str) -> str:
        if not self.fetch_recalls:
            return "Skipped"
        cache_key = product_ndc or pkg_ndc
        with self._cache_lock:
            if cache_key in self._recall_cache:
                return self._recall_cache[cache_key]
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
        status = "None found" if count == 0 else f"{count} record(s)"
        with self._cache_lock:
            self._recall_cache[cache_key] = status
        return status

    def _lookup_ndc_record(self, gtin14: str) -> tuple[dict, str, str] | None:
        with self._cache_lock:
            if gtin14 in self._ndc_cache:
                return self._ndc_cache[gtin14]

        candidates = _ndc_candidates(gtin14)
        if not candidates:
            return None

        # Combine all 3 hyphenation candidates into a single OR request.
        or_query = " OR ".join(f'packaging.package_ndc:"{c}"' for c in candidates)
        res = self._get_json(NDC_URL, self._params(or_query, limit=1))
        results = (res or {}).get("results") or []
        if not results:
            with self._cache_lock:
                self._ndc_cache[gtin14] = None
            return None

        ndc = results[0]
        cand_set = set(candidates)
        matched_entry = next(
            (p for p in (ndc.get("packaging") or []) if p.get("package_ndc") in cand_set),
            None,
        )
        pkg_ndc = (matched_entry or {}).get("package_ndc") or candidates[0]
        matched_pkg = (matched_entry or {}).get("description") or ""
        record = (ndc, pkg_ndc, matched_pkg)
        with self._cache_lock:
            self._ndc_cache[gtin14] = record
        return record

    def _lookup(self, barcode: Barcode, gtin14: str) -> ProductOverview | None:
        record = self._lookup_ndc_record(gtin14)
        if record is None:
            return None

        ndc, pkg_ndc, matched_pkg = record
        rx = self._get_rxnorm(pkg_ndc)
        recalls = self._get_recall_status(ndc.get("product_ndc"), pkg_ndc)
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