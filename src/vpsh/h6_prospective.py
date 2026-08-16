from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

try:
    import yfinance as yf
    from yfinance import EquityQuery
except Exception:  # pragma: no cover - import error is explained at call site
    yf = None
    EquityQuery = None

try:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception:  # pragma: no cover
    hashes = serialization = padding = rsa = AESGCM = None

from . import h6_susceptibility as h6v2


# ---------------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------------

def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2, allow_nan=True), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"), allow_nan=True).encode("utf-8")


def _load_protocol(path: str | Path) -> tuple[Path, dict]:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    return p, cfg.get("h6_prospective", cfg)


def _market_entries(cfg: dict) -> list[dict]:
    return [dict(x) for x in cfg.get("primary_markets", [])] + [dict(x) for x in cfg.get("reserve_markets", [])]


def _market_map(cfg: dict) -> dict[str, dict]:
    return {str(x["name"]).upper(): dict(x) for x in _market_entries(cfg)}


def _require_crypto() -> None:
    if any(x is None for x in (hashes, serialization, padding, rsa, AESGCM)):
        raise RuntimeError(
            "cryptography is required for blinded H6 prospective payloads. "
            "Install it once with: python -m pip install 'cryptography>=43'"
        )


def _module_source_path(name: str) -> Path:
    pkg = Path(h6v2.__file__).resolve().parent
    p = pkg / name
    if not p.exists():
        raise FileNotFoundError(f"locked VPSH source not found: {p}")
    return p


def _locked_source_hashes(cfg: dict) -> dict[str, str]:
    names = cfg.get("reproducibility", {}).get(
        "lock_source_files",
        ["h6_susceptibility.py", "operators.py", "hysteresis.py", "features.py", "data.py", "pipeline.py"],
    )
    return {str(n): _sha256_file(_module_source_path(str(n))) for n in names}


def _verify_locked_sources(lock: dict) -> None:
    expected = lock.get("locked_source_sha256", {})
    now = {name: _sha256_file(_module_source_path(name)) for name in expected}
    bad = {k: {"expected": expected[k], "actual": now[k]} for k in expected if expected[k] != now[k]}
    if bad:
        raise RuntimeError(
            "H6 prospective source lock mismatch. Do not continue a pre-registered protocol after code changes. "
            f"Start a new protocol version instead. Mismatches: {bad}"
        )


def _verify_locked_files(lock: dict) -> None:
    checks = {
        "protocol_config_sha256": lock.get("protocol_config_path"),
        "research_config_sha256": lock.get("research_config_path"),
        "universe_csv_sha256": lock.get("universe_csv_path"),
        "universe_manifest_sha256": lock.get("universe_manifest_path"),
        "h6_definition_config_sha256": lock.get("h6_definition_config_path"),
    }
    bad = {}
    for hash_key, path_value in checks.items():
        if not path_value or not lock.get(hash_key):
            continue
        path = Path(path_value)
        actual = _sha256_file(path) if path.exists() else "MISSING"
        if actual != lock[hash_key]:
            bad[hash_key] = {"path": str(path), "expected": lock[hash_key], "actual": actual}
    if bad:
        raise RuntimeError(
            "H6 prospective locked file changed after protocol initialization. "
            f"Start a new protocol version rather than editing the frozen design. Mismatches: {bad}"
        )


# ---------------------------------------------------------------------------
# Progress helpers
# ---------------------------------------------------------------------------

def _progress_disabled() -> bool:
    value = str(os.environ.get("H6P_NO_PROGRESS", "")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _pbar(*args, **kwargs):
    """tqdm wrapper; becomes a no-op when tqdm is unavailable or H6P_NO_PROGRESS=1."""
    if tqdm is None or _progress_disabled():
        kwargs["disable"] = True
    return tqdm(*args, **kwargs) if tqdm is not None else _NullProgress(*args, **kwargs)


class _NullProgress:
    def __init__(self, iterable=None, total=None, **kwargs):
        self.iterable = iterable
        self.total = total
    def __iter__(self):
        return iter(self.iterable or [])
    def update(self, n=1):
        return None
    def set_postfix(self, *args, **kwargs):
        return None
    def set_description(self, *args, **kwargs):
        return None
    def close(self):
        return None
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.close()
        return False


# ---------------------------------------------------------------------------
# Universe freeze + deterministic local-primary-equity cleaning
# ---------------------------------------------------------------------------

_NAME_FIELDS = ("longName", "shortName", "displayName", "name")
_EXCHANGE_FIELDS = ("exchange", "fullExchangeName")
_QUOTE_TYPE_FIELDS = ("quoteType", "typeDisp")
_COUNTRY_FIELDS = ("country",)
_MARKETCAP_FIELDS = ("marketCap", "intradaymarketcap")


def _screen_query_quotes(query, *, size: int, sort_field: str, sort_asc: bool, retries: int,
                         backoff_seconds: float, offset: int = 0) -> list[dict]:
    """Run one pre-specified Yahoo screener page with bounded retries."""
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            response = yf.screen(
                query,
                offset=int(offset),
                size=int(size),
                sortField=str(sort_field),
                sortAsc=bool(sort_asc),
            )
            quotes = response.get("quotes", []) if isinstance(response, dict) else []
            if quotes:
                return list(quotes)
        except Exception:
            pass
        if attempt < max(1, int(retries)):
            time.sleep(float(backoff_seconds) * (2 ** (attempt - 1)))
    return []


def _screen_all_pages(query, *, total_size: int, page_size: int, sort_field: str, sort_asc: bool,
                      retries: int, backoff_seconds: float) -> list[dict]:
    """Fetch a deterministic ranked candidate pool using Yahoo's documented offset paging."""
    total_size = max(1, int(total_size))
    page_size = max(1, min(250, int(page_size)))
    out: list[dict] = []
    seen: set[str] = set()
    for offset in range(0, total_size, page_size):
        want = min(page_size, total_size - offset)
        page = _screen_query_quotes(
            query,
            size=want,
            sort_field=sort_field,
            sort_asc=sort_asc,
            retries=retries,
            backoff_seconds=backoff_seconds,
            offset=offset,
        )
        if not page:
            break
        new_n = 0
        for q in page:
            sym = str(q.get("symbol", q.get("ticker", ""))).strip()
            if not sym or sym.lower() == "nan" or sym in seen:
                continue
            seen.add(sym)
            out.append(dict(q))
            new_n += 1
            if len(out) >= total_size:
                break
        if len(out) >= total_size or len(page) < want or new_n == 0:
            break
    return out


def _extract_screen_symbols(quotes: list[dict], label: str) -> tuple[list[str], pd.DataFrame]:
    df = pd.DataFrame(quotes)
    if df.empty:
        return [], df
    sym_col = "symbol" if "symbol" in df.columns else ("ticker" if "ticker" in df.columns else None)
    if sym_col is None:
        raise RuntimeError(f"Yahoo screener response for {label} has no symbol/ticker field; columns={list(df.columns)}")
    syms = []
    seen = set()
    for value in df[sym_col].astype(str):
        sym = value.strip()
        if not sym or sym.lower() == "nan" or sym in seen:
            continue
        seen.add(sym)
        syms.append(sym)
    return syms, df


def _screen_symbols(
    region: str,
    size: int,
    sort_field: str,
    sort_asc: bool,
    *,
    exchange_fallbacks: Iterable[str] | None = None,
    retries: int = 3,
    backoff_seconds: float = 1.0,
    page_size: int = 250,
) -> tuple[list[str], pd.DataFrame, str]:
    """Screen by region, then by pre-registered local exchanges if region is empty."""
    if yf is None or EquityQuery is None:
        raise RuntimeError("yfinance with EquityQuery/screen support is required")

    region_l = str(region).lower()
    q_region = EquityQuery("eq", ["region", region_l])
    quotes = _screen_all_pages(
        q_region,
        total_size=size,
        page_size=page_size,
        sort_field=sort_field,
        sort_asc=sort_asc,
        retries=retries,
        backoff_seconds=backoff_seconds,
    )
    syms, df = _extract_screen_symbols(quotes, f"region={region_l}")
    if syms:
        return syms, df, f"yfinance.screen:region={region_l}"

    exchanges = [str(x).upper() for x in (exchange_fallbacks or []) if str(x).strip()]
    if exchanges:
        q_ex = EquityQuery("is-in", ["exchange", *exchanges])
        quotes = _screen_all_pages(
            q_ex,
            total_size=size,
            page_size=page_size,
            sort_field=sort_field,
            sort_asc=sort_asc,
            retries=retries,
            backoff_seconds=backoff_seconds,
        )
        syms, df = _extract_screen_symbols(quotes, f"exchange in {exchanges}")
        if syms:
            return syms, df, "yfinance.screen:exchange_fallback=" + ",".join(exchanges)

    raise RuntimeError(
        f"Yahoo screener returned zero equities for region={region_l} after {max(1,int(retries))} attempts"
        + (f" and pre-specified exchange fallback {exchanges}" if exchanges else "")
    )


def _first_nonempty(mapping: dict | pd.Series | None, keys: Iterable[str]) -> str | None:
    if mapping is None:
        return None
    for key in keys:
        try:
            value = mapping.get(key)
        except Exception:
            continue
        if value is None:
            continue
        value = str(value).strip()
        if value and value.lower() not in {"nan", "none", "null"}:
            return value
    return None


def _norm_ascii(text: str | None) -> str:
    if not text:
        return ""
    x = unicodedata.normalize("NFKD", str(text))
    x = "".join(ch for ch in x if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", x).strip().upper()


def _issuer_key(name: str | None) -> str:
    """Conservative issuer key for dual-list/share-class de-duplication."""
    x = _norm_ascii(name)
    if not x:
        return ""
    # Remove share-class/preference annotations but keep substantive parentheticals.
    x = re.sub(r"\((?:CLASS\s*[A-Z0-9]+|[12]?P|PREF(?:ERRED)?|ORD(?:INARY)?)\)", " ", x)
    x = re.sub(r"\b(?:CLASS\s*[A-Z0-9]+|PREFERRED|PREFERENCE|PREF|PFD|ORDINARY)\b", " ", x)
    x = re.sub(r"[^A-Z0-9]+", " ", x)
    legal = {
        "INC", "INCORPORATED", "CORP", "CORPORATION", "COMPANY", "CO", "LIMITED", "LTD",
        "PLC", "PCL", "SA", "SAB", "NV", "AG", "SE", "SPA", "BV", "BERHAD", "BHD",
        "PUBLIC", "PT", "TBK",
    }
    toks = [t for t in x.split() if t not in legal]
    return " ".join(toks).strip()


def _name_exclusion_reason(name: str | None) -> str | None:
    x = _norm_ascii(name)
    if not x:
        return None
    patterns = [
        (r"\b(?:DEPOSITARY|DEPOSITORY)\s+RECEIPT", "depositary_receipt_name"),
        (r"\b(?:ADR|GDR|BDR|CDR|CDRN|SDR)\b", "depositary_receipt_name"),
        (r"\bCAD\s+HEDGED\b", "canadian_cdr_name"),
        (r"\bDAILY\s+LEVERAGE\s+CERTIFICATE\b|\bDLC\b", "structured_certificate_name"),
        (r"\b(?:WARRANT|RIGHTS?|CERTIFICATE)\b", "non_ordinary_security_name"),
        (r"\b(?:PREFERRED|PREFERENCE|PREF|PFD)\b|\([12]?P\)", "preferred_share_name"),
        (r"\b(?:ETF|ETN|EXCHANGE TRADED FUND|MUTUAL FUND)\b", "fund_or_etp_name"),
    ]
    for pat, reason in patterns:
        if re.search(pat, x):
            return reason
    return None


def _symbol_exclusion_reason(market: str, symbol: str, cfg: dict) -> str | None:
    """Country-specific symbol guards for non-common/non-primary instruments.

    These guards are part of the prospective universe definition and operate
    before H6 outcomes exist. They intentionally prefer false-negative
    inclusion (drop uncertain special classes) over contaminating a local
    common-equity universe with preferred shares, DRs, NVDRs, foreign-board
    lines, or multi-security units.
    """
    m = str(market).upper()
    s = str(symbol).upper()

    # Canada / TSX: Yahoo commonly normalises TSX preference-share symbols
    # such as ENB.PR.A to ENB-PA.TO / ENB-PY.TO. Common shares do not carry
    # this -P* class marker.
    if m == "CANADA":
        base = re.sub(r"\.(?:TO|V|CN|NE)$", "", s)
        if re.search(r"-(?:PR[.\-]?[A-Z0-9]+|P[A-Z0-9]+)$", base):
            return "canada_preferred_share_symbol"

    if m == "BRAZIL":
        mt = re.search(r"([A-Z0-9]{4})(\d{1,2})\.SA$", s)
        if mt:
            code = int(mt.group(2))
            # B3 official BDR codes: sponsored II/III = 32/33;
            # unsponsored = 34/35.
            if code in {32, 33, 34, 35}:
                return "brazil_bdr_symbol"
            # B3: 3 = ordinary/common shares; 4/5/6/7/8 are preferred
            # share classes. H6P is explicitly a common-equity universe.
            if code in {4, 5, 6, 7, 8}:
                return "brazil_preferred_share_symbol"
            # B3: 11 includes Units (bundles of common/preferred shares) and
            # other non-single-common-share instruments.
            if code == 11:
                return "brazil_unit_symbol"
            # Subscription rights/receipts and other numbered cash-market
            # instruments are outside the local-primary common-share design.
            if code != 3:
                return "brazil_non_common_share_symbol"

    if m == "THAILAND":
        # SET explicitly identifies -R as NVDR (Non-Voting Depository Receipt)
        # and -F as the foreign-board line. Neither is the local common share.
        if re.search(r"-R\.BK$", s):
            return "thailand_nvdr_symbol"
        if re.search(r"-F\.BK$", s):
            return "thailand_foreign_share_symbol"
        # SET preferred-share lines use a -P marker (e.g. KTB-P).
        if re.search(r"-P\.BK$", s):
            return "thailand_preferred_share_symbol"
        # Separate DR products use the frozen issuer-number suffix convention.
        issuers = [str(x).zfill(2) for x in cfg.get("thailand_dr_issuer_numbers", ["01", "03", "06", "13", "19", "80"])]
        if any(re.search(rf"[A-Z0-9]{{1,8}}{re.escape(code)}\.BK$", s) for code in issuers):
            return "thailand_dr_symbol"
    return None


def _normalise_country(x: str | None) -> str:
    return re.sub(r"[^A-Z]", "", _norm_ascii(x))


def _allowed_country(country: str | None, allowlist: Iterable[str]) -> bool:
    c = _normalise_country(country)
    if not c:
        return False
    allowed = {_normalise_country(x) for x in allowlist}
    return c in allowed


def _load_metadata_cache(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            sym = str(row.get("symbol", "")).strip()
            if sym:
                out[sym] = row
        except Exception:
            continue
    return out


def _append_metadata_cache(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_jsonable(row), sort_keys=True, allow_nan=True) + "\n")


def _fetch_ticker_metadata(symbol: str, retries: int, backoff_seconds: float) -> dict:
    last_error = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            info = yf.Ticker(symbol).get_info() or {}
            return {
                "symbol": symbol,
                "status": "OK",
                "fetched_utc": _utcnow(),
                "quoteType": info.get("quoteType"),
                "exchange": info.get("exchange"),
                "fullExchangeName": info.get("fullExchangeName"),
                "country": info.get("country"),
                "longName": info.get("longName"),
                "shortName": info.get("shortName"),
                "underlyingSymbol": info.get("underlyingSymbol"),
                "marketCap": info.get("marketCap"),
                "currency": info.get("currency"),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max(1, int(retries)):
                time.sleep(float(backoff_seconds) * (2 ** (attempt - 1)))
    return {"symbol": symbol, "status": "ERROR", "fetched_utc": _utcnow(), "error": last_error}


def _pre_filter_candidate(market: str, symbol: str, screen_row: dict, policy: dict) -> str | None:
    qtype = _first_nonempty(screen_row, _QUOTE_TYPE_FIELDS)
    if qtype and _norm_ascii(qtype) not in {"EQUITY", "STOCK", "STOCKS"}:
        return "screen_quote_type_not_equity"
    allowed_ex = [str(x).upper() for x in policy.get("allowed_exchanges", [])]
    ex = _first_nonempty(screen_row, _EXCHANGE_FIELDS)
    if allowed_ex and ex and str(ex).upper() not in allowed_ex:
        return "screen_exchange_not_local"
    name = _first_nonempty(screen_row, _NAME_FIELDS)
    reason = _name_exclusion_reason(name)
    if reason:
        return reason
    return _symbol_exclusion_reason(market, symbol, policy)


def _post_filter_candidate(market: str, symbol: str, screen_row: dict, meta: dict, policy: dict) -> tuple[str | None, dict]:
    if str(meta.get("status", "")).upper() != "OK":
        return "metadata_unresolved", {}
    qtype = _first_nonempty(meta, _QUOTE_TYPE_FIELDS) or _first_nonempty(screen_row, _QUOTE_TYPE_FIELDS)
    if _norm_ascii(qtype) not in {"EQUITY", "STOCK", "STOCKS"}:
        return "metadata_quote_type_not_equity", {}
    allowed_ex = [str(x).upper() for x in policy.get("allowed_exchanges", [])]
    ex = _first_nonempty(meta, _EXCHANGE_FIELDS) or _first_nonempty(screen_row, _EXCHANGE_FIELDS)
    if allowed_ex and (not ex or str(ex).upper() not in allowed_ex):
        return "metadata_exchange_not_local", {}
    name = _first_nonempty(meta, _NAME_FIELDS) or _first_nonempty(screen_row, _NAME_FIELDS)
    if not name:
        return "issuer_name_missing", {}
    reason = _name_exclusion_reason(name) or _symbol_exclusion_reason(market, symbol, policy)
    if reason:
        return reason, {}
    allow_countries = list(policy.get("issuer_country_allowlist", []) or [])
    country = _first_nonempty(meta, _COUNTRY_FIELDS)
    if allow_countries and not _allowed_country(country, allow_countries):
        return "issuer_country_not_local", {}
    key = _issuer_key(name)
    if not key:
        return "issuer_key_missing", {}
    return None, {
        "issuer_name": name,
        "issuer_key": key,
        "issuer_country": country,
        "metadata_exchange": ex,
        "metadata_quote_type": qtype,
        "metadata_market_cap": meta.get("marketCap"),
        "underlying_symbol": meta.get("underlyingSymbol"),
    }


def _clean_market_candidates(market: str, raw: pd.DataFrame, policy: dict, *, cache_path: Path,
                             metadata_retries: int, metadata_backoff: float, workers: int,
                             clean_target: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return deterministic clean top-ranked local ordinary-equity candidates + exclusion audit."""
    if raw.empty:
        return raw.copy(), pd.DataFrame(), {"raw_candidates": 0, "clean_candidates": 0}
    sym_col = "symbol" if "symbol" in raw.columns else "ticker"
    records = []
    for rank, (_, row) in enumerate(raw.iterrows(), start=1):
        d = row.to_dict()
        symbol = str(d.get(sym_col, "")).strip()
        if symbol:
            records.append((rank, symbol, d))

    exclusions: list[dict] = []
    survivors: list[tuple[int, str, dict]] = []
    for rank, symbol, d in records:
        reason = _pre_filter_candidate(market, symbol, d, policy)
        if reason:
            exclusions.append({"market": market, "ticker": symbol, "candidate_rank": rank, "reason": reason, "stage": "pre_metadata"})
        else:
            survivors.append((rank, symbol, d))

    cache = _load_metadata_cache(cache_path)
    enriched: list[dict] = []
    issuer_seen: dict[str, dict] = {}
    exchange_priority = {str(x).upper(): i for i, x in enumerate(policy.get("exchange_priority", policy.get("allowed_exchanges", [])))}
    batch_size = max(1, int(policy.get("metadata_batch_size", 32)))
    cached_initial = sum(1 for _, sym, _ in survivors if sym in cache)
    fetched_now = 0
    processed_now = 0

    # Scan the ranked pool in fixed batches and stop only after the pre-specified
    # clean target has been reached. This limits Yahoo metadata calls without
    # allowing results to affect the stopping decision.
    meta_bar = _pbar(
        total=len(survivors),
        desc=f"H6P {market} metadata",
        unit="ticker",
        dynamic_ncols=True,
        leave=False,
    )
    meta_bar.set_postfix(raw=len(records), pre_ok=len(survivors), cache=cached_initial, clean=0, excluded=len(exclusions))
    try:
        for j in range(0, len(survivors), batch_size):
            batch = survivors[j:j + batch_size]
            missing = [sym for _, sym, _ in batch if sym not in cache]
            if missing:
                meta_bar.set_postfix(phase="Yahoo metadata", clean=len(enriched), excluded=len(exclusions), cache=cached_initial, fetch=fetched_now)
                with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                    fut = {ex.submit(_fetch_ticker_metadata, sym, metadata_retries, metadata_backoff): sym for sym in missing}
                    for f in as_completed(fut):
                        row = f.result()
                        cache[row["symbol"]] = row
                        _append_metadata_cache(cache_path, row)
                        fetched_now += 1

            for rank, symbol, d in batch:
                meta = cache.get(symbol, {"symbol": symbol, "status": "ERROR", "error": "cache_missing_after_fetch"})
                reason, extra = _post_filter_candidate(market, symbol, d, meta, policy)
                if reason:
                    exclusions.append({
                        "market": market, "ticker": symbol, "candidate_rank": rank, "reason": reason,
                        "stage": "post_metadata", "issuer_country": meta.get("country"),
                        "issuer_name": meta.get("longName") or meta.get("shortName"),
                        "metadata_exchange": meta.get("exchange"),
                    })
                    continue
                ex_code = str(extra.get("metadata_exchange") or "").upper()
                priority = exchange_priority.get(ex_code, 999)
                candidate = {
                    "market": market,
                    "ticker": symbol,
                    "candidate_rank_raw": rank,
                    "snapshot_region": policy.get("region"),
                    "snapshot_source": policy.get("snapshot_source"),
                    "screen_exchange": _first_nonempty(d, _EXCHANGE_FIELDS),
                    "screen_quote_type": _first_nonempty(d, _QUOTE_TYPE_FIELDS),
                    "screen_name": _first_nonempty(d, _NAME_FIELDS),
                    "screen_market_cap": _first_nonempty(d, _MARKETCAP_FIELDS),
                    "exchange_priority": priority,
                    **extra,
                }
                key = extra["issuer_key"]
                old = issuer_seen.get(key)
                if old is None:
                    issuer_seen[key] = candidate
                    enriched.append(candidate)
                else:
                    # Deterministic local-primary selection: lower exchange-priority
                    # index first, then better original screener rank.
                    old_order = (int(old.get("exchange_priority", 999)), int(old.get("candidate_rank_raw", 10**9)))
                    new_order = (priority, rank)
                    if new_order < old_order:
                        exclusions.append({"market": market, "ticker": old["ticker"], "candidate_rank": old["candidate_rank_raw"], "reason": "duplicate_issuer_nonprimary_listing", "stage": "dedupe", "issuer_key": key})
                        enriched.remove(old)
                        issuer_seen[key] = candidate
                        enriched.append(candidate)
                    else:
                        exclusions.append({"market": market, "ticker": symbol, "candidate_rank": rank, "reason": "duplicate_issuer_nonprimary_listing", "stage": "dedupe", "issuer_key": key})

            processed_now += len(batch)
            meta_bar.update(len(batch))
            meta_bar.set_postfix(
                phase="filter+dedupe",
                clean=len(enriched),
                excluded=len(exclusions),
                cache=cached_initial,
                fetched=fetched_now,
            )
            if len(enriched) >= int(clean_target):
                break
    finally:
        meta_bar.set_postfix(clean=len(enriched), excluded=len(exclusions), fetched=fetched_now, target=int(clean_target))
        meta_bar.close()

    clean = pd.DataFrame(enriched)
    if not clean.empty:
        clean = clean.sort_values(["candidate_rank_raw", "exchange_priority", "ticker"], kind="stable").head(int(clean_target)).reset_index(drop=True)
        clean["candidate_rank"] = np.arange(1, len(clean) + 1)
    exdf = pd.DataFrame(exclusions)
    counts = exdf["reason"].value_counts().to_dict() if not exdf.empty else {}
    audit = {
        "raw_candidates": len(records),
        "pre_metadata_survivors": len(survivors),
        "clean_candidates": int(len(clean)),
        "excluded_total": int(len(exdf)),
        "exclusion_reason_counts": {str(k): int(v) for k, v in counts.items()},
        "clean_target": int(clean_target),
        "metadata_cache": str(cache_path),
        "metadata_cache_hits_at_start": int(cached_initial),
        "metadata_fetched_this_run": int(fetched_now),
        "metadata_candidates_processed": int(processed_now),
    }
    return clean, exdf, audit


def freeze_prospective_universe(
    protocol_config: str | Path,
    base_research_config: str | Path,
    out_universe: str | Path,
    out_research_config: str | Path,
    out_manifest: str | Path,
) -> dict:
    protocol_path, cfg = _load_protocol(protocol_config)
    base_path = Path(base_research_config)
    base = yaml.safe_load(base_path.read_text(encoding="utf-8-sig"))
    snap = cfg.get("universe_snapshot", {})
    clean_cfg = cfg.get("universe_cleaning", {})
    pool_size = int(snap.get("raw_candidate_pool_per_market", snap.get("candidates_per_market", 500)))
    max_pool_size = int(snap.get("max_raw_candidate_pool_per_market", max(pool_size, 2500)))
    pool_expand_step = int(snap.get("candidate_pool_expansion_step", pool_size))
    if max_pool_size < pool_size:
        max_pool_size = pool_size
    if pool_expand_step <= 0:
        pool_expand_step = pool_size
    page_size = int(snap.get("screen_page_size", 250))
    sort_field = str(snap.get("sort_field", "intradaymarketcap"))
    sort_asc = bool(snap.get("sort_ascending", False))
    screen_retries = int(snap.get("screen_retries", 3))
    screen_backoff = float(snap.get("screen_retry_backoff_seconds", 1.0))
    exchange_fallback_map = {str(k).lower(): list(v or []) for k, v in (snap.get("exchange_fallbacks", {}) or {}).items()}
    policy_map = {str(k).upper(): dict(v or {}) for k, v in (clean_cfg.get("market_policies", {}) or {}).items()}
    clean_target = int(clean_cfg.get("clean_target_per_market", 225))
    min_clean_primary = int(clean_cfg.get("minimum_clean_candidates_primary", 180))
    min_clean_reserve = int(clean_cfg.get("minimum_clean_candidates_reserve", 180))
    metadata_retries = int(clean_cfg.get("metadata_retries", 2))
    metadata_backoff = float(clean_cfg.get("metadata_retry_backoff_seconds", 1.0))
    workers = int(clean_cfg.get("metadata_workers", 6))

    out_u = Path(out_universe)
    out_r = Path(out_research_config)
    out_m = Path(out_manifest)
    raw_path = out_u.with_name(out_u.stem + "_raw" + out_u.suffix)
    exclusion_path = out_u.with_name(out_u.stem + "_exclusions.csv")
    cache_path = out_u.with_name(out_u.stem + "_metadata_cache.jsonl")
    out_u.parent.mkdir(parents=True, exist_ok=True)
    out_r.parent.mkdir(parents=True, exist_ok=True)
    out_m.parent.mkdir(parents=True, exist_ok=True)

    rows_clean: list[pd.DataFrame] = []
    rows_raw: list[pd.DataFrame] = []
    rows_excl: list[pd.DataFrame] = []
    market_audit = {}
    research = json.loads(json.dumps(base))
    research.setdefault("markets", {})
    primary_names = {str(x["name"]).upper() for x in cfg.get("primary_markets", [])}
    reserve_names = {str(x["name"]).upper() for x in cfg.get("reserve_markets", [])}
    unavailable_reserve_markets = {}

    entries = _market_entries(cfg)
    market_bar = _pbar(entries, desc="H6P clean universe", unit="market", dynamic_ncols=True)
    for entry in market_bar:
        name = str(entry["name"]).upper()
        market_bar.set_description(f"H6P {name}")
        market_bar.set_postfix(phase="screening")
        region = str(entry["region"]).lower()
        benchmark = str(entry["benchmark"])
        tier = "primary" if name in primary_names else "reserve"
        exchanges = list(entry.get("exchanges", exchange_fallback_map.get(region, [])) or [])
        policy = dict(policy_map.get(name, {}))
        policy.setdefault("allowed_exchanges", exchanges)
        policy.setdefault("exchange_priority", policy.get("allowed_exchanges", exchanges))
        policy["region"] = region
        policy["thailand_dr_issuer_numbers"] = clean_cfg.get("thailand_dr_issuer_numbers", ["01", "03", "06", "13", "19", "80"])

        # Candidate-depth expansion is determined only by universe-cleaning feasibility,
        # never by H6 outcomes. This prevents highly-capitalised DRs/cross-listings
        # (notably Brazil BDRs) from monopolising the first 500 ranked results.
        threshold = min_clean_primary if name in primary_names else min_clean_reserve
        requested_pool = int(pool_size)
        pool_attempts: list[dict] = []
        syms = []
        raw = pd.DataFrame()
        clean = pd.DataFrame()
        exdf = pd.DataFrame()
        caudit = {}
        screen_source = None
        screen_exc = None
        while True:
            market_bar.set_postfix(phase="screening", requested_raw=requested_pool)
            try:
                syms, raw, screen_source = _screen_symbols(
                    region,
                    size=requested_pool,
                    sort_field=sort_field,
                    sort_asc=sort_asc,
                    exchange_fallbacks=exchanges,
                    retries=screen_retries,
                    backoff_seconds=screen_backoff,
                    page_size=page_size,
                )
            except Exception as exc:
                screen_exc = exc
                break

            market_bar.set_postfix(phase="cleaning", raw=len(raw), requested_raw=requested_pool, source=screen_source)
            raw = raw.copy()
            raw["market"] = name
            raw["candidate_rank_raw"] = np.arange(1, len(raw) + 1)
            raw["snapshot_region"] = region
            raw["snapshot_source"] = screen_source
            policy["snapshot_source"] = screen_source
            clean, exdf, caudit = _clean_market_candidates(
                name,
                raw,
                policy,
                cache_path=cache_path,
                metadata_retries=metadata_retries,
                metadata_backoff=metadata_backoff,
                workers=workers,
                clean_target=clean_target,
            )
            pool_attempts.append({
                "requested_raw_candidates": int(requested_pool),
                "returned_raw_candidates": int(len(raw)),
                "clean_candidates": int(len(clean)),
                "excluded_total": int(len(exdf)),
            })
            market_bar.set_postfix(
                phase="validated", raw=len(raw), clean=len(clean), excluded=len(exdf),
                requested_raw=requested_pool,
            )
            if len(clean) >= int(clean_target):
                break
            # If Yahoo returned fewer rows than requested, the ranked screen is exhausted.
            if len(raw) < requested_pool or requested_pool >= max_pool_size:
                break
            next_pool = min(int(max_pool_size), int(requested_pool + pool_expand_step))
            if next_pool <= requested_pool:
                break
            if tqdm is not None and not _progress_disabled():
                tqdm.write(
                    f"H6P {name}: clean={len(clean)} < target={clean_target} "
                    f"(minimum acceptable={threshold}); expanding ranked Yahoo pool "
                    f"{requested_pool} -> {next_pool}"
                )
            requested_pool = next_pool

        if screen_exc is not None:
            exc = screen_exc
            if name in primary_names:
                raise RuntimeError(
                    f"PRIMARY market {name} could not be frozen prospectively: {exc}. "
                    "All primary markets must be available before H6P initialization."
                ) from exc
            reason = f"{type(exc).__name__}: {exc}"
            unavailable_reserve_markets[name] = reason
            market_bar.set_postfix(phase="skipped", status="UNAVAILABLE_AT_FREEZE")
            market_audit[name] = {
                "tier": tier, "availability_status": "UNAVAILABLE_AT_FREEZE", "region": region,
                "benchmark": benchmark, "raw_candidate_count": 0, "clean_candidate_count": 0,
                "screen_source": None, "exchange_fallbacks": exchanges, "reason": reason, "first_10": [],
                "candidate_pool_attempts": pool_attempts,
            }
            continue

        # Persist only the final ranked pool and its matching exclusion audit. Earlier
        # expansion attempts are represented by candidate_pool_attempts, avoiding duplicates.
        rows_raw.append(raw)
        if not exdf.empty:
            rows_excl.append(exdf)

        if len(clean) < threshold:
            reason = (
                f"only {len(clean)} clean local-primary ordinary-equity candidates (< required={threshold}) "
                f"after expanding ranked Yahoo pool through requested={requested_pool}, returned={len(raw)}, "
                f"max={max_pool_size}"
            )
            if name in primary_names:
                # Write partial audit artifacts before refusing to freeze, so the cause can
                # be inspected without rerunning metadata retrieval.
                pd.concat(rows_raw, ignore_index=True, sort=False).to_csv(raw_path, index=False)
                pd.concat(rows_excl, ignore_index=True, sort=False).to_csv(exclusion_path, index=False)
                raise RuntimeError(
                    f"PRIMARY market {name}: {reason}. Inspect {exclusion_path.name} and metadata cache before init."
                )
            unavailable_reserve_markets[name] = reason
            market_bar.set_postfix(phase="skipped", status="UNAVAILABLE_AFTER_CLEANING", clean=len(clean))
            market_audit[name] = {
                "tier": tier, "availability_status": "UNAVAILABLE_AFTER_CLEANING", "region": region,
                "benchmark": benchmark, "raw_candidate_count": int(len(raw)), "clean_candidate_count": int(len(clean)),
                "screen_source": screen_source, "exchange_fallbacks": exchanges, "cleaning": caudit,
                "reason": reason, "first_10_raw": syms[:10], "first_10_clean": clean.get("ticker", pd.Series(dtype=str)).head(10).tolist(),
                "candidate_pool_attempts": pool_attempts,
            }
            continue

        rows_clean.append(clean)
        market_audit[name] = {
            "tier": tier,
            "availability_status": "AVAILABLE",
            "region": region,
            "benchmark": benchmark,
            "raw_candidate_count": int(len(raw)),
            "clean_candidate_count": int(len(clean)),
            "screen_source": screen_source,
            "exchange_fallbacks": exchanges,
            "allowed_exchanges": policy.get("allowed_exchanges", []),
            "issuer_country_allowlist": policy.get("issuer_country_allowlist", []),
            "cleaning": caudit,
            "candidate_pool_attempts": pool_attempts,
            "candidate_pool_initial": int(pool_size),
            "candidate_pool_max": int(max_pool_size),
            "candidate_pool_expansion_step": int(pool_expand_step),
            "first_10_raw": syms[:10],
            "first_10_clean": clean["ticker"].head(10).tolist(),
        }
        market_bar.set_postfix(phase="done", clean=len(clean), excluded=len(exdf))
        if tqdm is not None and not _progress_disabled():
            tqdm.write(f"H6P {name}: raw={len(raw)} clean={len(clean)} excluded={len(exdf)} source={screen_source}")
        template_market = base.get("markets", {}).get("JAPAN") or next(iter(base.get("markets", {}).values()))
        research["markets"][name] = {
            "role": "locked_confirmatory",
            "benchmark": benchmark,
            "calibration_start": template_market["calibration_start"],
            "calibration_end": template_market["calibration_end"],
            "study_start": template_market["study_start"],
            "selection_method": str(entry.get("selection_method", "dollar_volume")),
            "h6_prospective": True,
            "h6_region": region,
            "h6_universe_available_at_freeze": True,
            "h6_clean_candidate_count": int(len(clean)),
            "h6_universe_cleaning_policy": "local_primary_ordinary_equity_v1",
        }

    clean_df = pd.concat(rows_clean, ignore_index=True) if rows_clean else pd.DataFrame(columns=["market", "ticker"])
    raw_df = pd.concat(rows_raw, ignore_index=True, sort=False) if rows_raw else pd.DataFrame(columns=["market", "symbol"])
    excl_df = pd.concat(rows_excl, ignore_index=True, sort=False) if rows_excl else pd.DataFrame(columns=["market", "ticker", "reason", "stage"])
    clean_df.to_csv(out_u, index=False)
    raw_df.to_csv(raw_path, index=False)
    excl_df.to_csv(exclusion_path, index=False)
    out_r.write_text(yaml.safe_dump(research, sort_keys=False, allow_unicode=True), encoding="utf-8")

    manifest = {
        "created_utc": _utcnow(),
        "protocol_config": str(protocol_path),
        "protocol_sha256": _sha256_file(protocol_path),
        "base_research_config_sha256": _sha256_file(base_path),
        "universe_snapshot_policy": "current-listed Yahoo EquityQuery ranked pool; cleaned to local-primary ordinary equities; not point-in-time membership",
        "raw_candidate_pool_per_market": pool_size,
        "screen_page_size": page_size,
        "clean_target_per_market": clean_target,
        "minimum_clean_candidates_primary": min_clean_primary,
        "minimum_clean_candidates_reserve": min_clean_reserve,
        "sort_field": sort_field,
        "sort_ascending": sort_asc,
        "screen_retries": screen_retries,
        "screen_retry_backoff_seconds": screen_backoff,
        "metadata_retries": metadata_retries,
        "metadata_workers": workers,
        "cleaning_policy_version": "local_primary_ordinary_equity_v1",
        "cleaning_policy": {
            "quote_type": "EQUITY only",
            "local_exchange_allowlists": True,
            "issuer_country_allowlists": True,
            "exclude_depositary_receipts": True,
            "exclude_preferred_warrants_rights_certificates_etp": True,
            "market_specific_symbol_guards": ["B3 BDR 32/33/34/35", "SET DR issuer-number suffix"],
            "dedupe": "one security per normalized issuer; choose exchange_priority then original market-cap rank",
            "metadata_unknown_policy": "exclude",
        },
        "markets": market_audit,
        "available_markets": [m for m, a in market_audit.items() if a.get("availability_status") == "AVAILABLE"],
        "unavailable_reserve_markets": unavailable_reserve_markets,
        "unavailable_reserve_policy": "Reserve markets unavailable at screen/clean freeze are permanently skipped; primary-market unavailability is fatal.",
        "universe_csv": str(out_u),
        "raw_universe_csv": str(raw_path),
        "exclusions_csv": str(exclusion_path),
        "metadata_cache_jsonl": str(cache_path),
        "metadata_cache_sha256": _sha256_file(cache_path) if cache_path.exists() else None,
        "universe_csv_sha256": _sha256_file(out_u),
        "raw_universe_csv_sha256": _sha256_file(raw_path),
        "exclusions_csv_sha256": _sha256_file(exclusion_path),
        "prospective_research_config_sha256": _sha256_file(out_r),
    }
    _write_json(out_m, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Append-only audit chain + registry
# ---------------------------------------------------------------------------

def _audit_path(root: Path) -> Path:
    return root / "H6P_audit_log.jsonl"


def _append_audit(root: Path, action: str, payload: dict) -> dict:
    p = _audit_path(root)
    prev_hash = "GENESIS"
    seq = 1
    if p.exists():
        lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        if lines:
            prev = json.loads(lines[-1])
            prev_hash = str(prev["entry_hash"])
            seq = int(prev["seq"]) + 1
    core = {"seq": seq, "timestamp_utc": _utcnow(), "action": action, "payload": _jsonable(payload), "prev_hash": prev_hash}
    entry_hash = _sha256_bytes(_canonical_bytes(core))
    entry = {**core, "entry_hash": entry_hash}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True, allow_nan=True) + "\n")
    return entry


def _verify_audit(root: Path) -> None:
    p = _audit_path(root)
    if not p.exists():
        raise RuntimeError("prospective audit log missing")
    prev_hash = "GENESIS"
    seq = 1
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if int(e["seq"]) != seq or str(e["prev_hash"]) != prev_hash:
            raise RuntimeError("H6 prospective audit-chain sequence/hash linkage failed")
        core = {k: e[k] for k in ("seq", "timestamp_utc", "action", "payload", "prev_hash")}
        want = _sha256_bytes(_canonical_bytes(core))
        if want != e["entry_hash"]:
            raise RuntimeError(f"H6 prospective audit-chain content hash failed at seq={seq}")
        prev_hash = e["entry_hash"]
        seq += 1


def _registry_path(root: Path) -> Path:
    return root / "H6P_registry.json"


def _load_registry(root: str | Path) -> tuple[Path, dict]:
    root = Path(root)
    _verify_audit(root)
    reg = _read_json(_registry_path(root))
    lock = _read_json(root / "H6P_protocol_lock.json")
    if reg.get("protocol_lock_sha256") != _sha256_file(root / "H6P_protocol_lock.json"):
        raise RuntimeError("protocol lock hash mismatch in registry")
    _verify_locked_sources(lock)
    _verify_locked_files(lock)
    return root, reg


def _save_registry(root: Path, reg: dict, action: str, payload: dict) -> None:
    reg["updated_utc"] = _utcnow()
    _write_json(_registry_path(root), reg)
    _append_audit(root, action, payload)


def _source_artifact_hashes(run_dir: Path) -> dict[str, str]:
    names = [
        "summary.json", "event_summaries.csv", "event_block_paths.parquet",
        "z_idiosyncratic_logvol.parquet", "market_stress.parquet",
        "event_core_assets.csv", "event_ridge_alpha.json", "study_manifest.json",
    ]
    out = {}
    for name in names:
        p = run_dir / name
        if not p.exists():
            raise FileNotFoundError(f"prospective market run missing required artifact: {p}")
        out[name] = _sha256_file(p)
    return out


def _check_exploratory_runs(paths: Iterable[str | Path], expected: list[str]) -> dict:
    got = {}
    for p0 in paths:
        p = Path(p0)
        s = _read_json(p / "summary.json")
        m = str(s["market"]).upper()
        got[m] = {
            "run_dir": str(p.resolve()),
            "summary_sha256": _sha256_file(p / "summary.json"),
            "event_summaries_sha256": _sha256_file(p / "event_summaries.csv"),
            "event_block_paths_sha256": _sha256_file(p / "event_block_paths.parquet"),
        }
    if set(got) != set(map(str.upper, expected)):
        raise ValueError(f"exploratory run markets must be exactly {expected}; got {sorted(got)}")
    return got


# ---------------------------------------------------------------------------
# Hybrid encryption: RSA-OAEP wraps an AES-256-GCM data key.
# ---------------------------------------------------------------------------

def _generate_keypair(private_key_out: Path, public_key_out: Path) -> dict:
    _require_crypto()
    if private_key_out.exists():
        raise FileExistsError(f"private key already exists: {private_key_out}")
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    private_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    private_key_out.parent.mkdir(parents=True, exist_ok=True)
    public_key_out.parent.mkdir(parents=True, exist_ok=True)
    private_key_out.write_bytes(private_pem)
    public_key_out.write_bytes(public_pem)
    return {
        "public_key_sha256": _sha256_bytes(public_pem),
        "private_key_sha256": _sha256_bytes(private_pem),
        "public_key_bits": 3072,
    }


def _encrypt_payload(public_key_path: Path, payload: bytes, aad: bytes) -> dict:
    _require_crypto()
    pub_pem = public_key_path.read_bytes()
    pub = serialization.load_pem_public_key(pub_pem)
    aes_key = os.urandom(32)
    nonce = os.urandom(12)
    ct = AESGCM(aes_key).encrypt(nonce, payload, aad)
    wrapped = pub.encrypt(
        aes_key,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return {
        "format": "H6P-HYBRID-1",
        "aad_b64": base64.b64encode(aad).decode(),
        "nonce_b64": base64.b64encode(nonce).decode(),
        "wrapped_key_b64": base64.b64encode(wrapped).decode(),
        "ciphertext_b64": base64.b64encode(ct).decode(),
        "plaintext_sha256": _sha256_bytes(payload),
        "public_key_sha256": _sha256_bytes(pub_pem),
    }


def _decrypt_payload(private_key_path: Path, container: dict) -> bytes:
    _require_crypto()
    private = serialization.load_pem_private_key(private_key_path.read_bytes(), password=None)
    wrapped = base64.b64decode(container["wrapped_key_b64"])
    aes_key = private.decrypt(
        wrapped,
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    aad = base64.b64decode(container["aad_b64"])
    nonce = base64.b64decode(container["nonce_b64"])
    ct = base64.b64decode(container["ciphertext_b64"])
    pt = AESGCM(aes_key).decrypt(nonce, ct, aad)
    if _sha256_bytes(pt) != container["plaintext_sha256"]:
        raise RuntimeError("decrypted H6 prospective payload hash mismatch")
    return pt


# ---------------------------------------------------------------------------
# Protocol initialization/status/collection
# ---------------------------------------------------------------------------

def init_protocol(
    protocol_config: str | Path,
    research_config: str | Path,
    universe_csv: str | Path,
    universe_manifest: str | Path,
    h6_definition_config: str | Path,
    exploratory_runs: Iterable[str | Path],
    root_dir: str | Path,
    private_key_out: str | Path,
) -> dict:
    protocol_path, cfg = _load_protocol(protocol_config)
    root = Path(root_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"prospective protocol directory must be new/empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "encrypted").mkdir()
    (root / "market_audit").mkdir()
    public_key = root / "H6P_public_key.pem"
    key_info = _generate_keypair(Path(private_key_out), public_key)

    expected_expl = [str(x).upper() for x in cfg.get("frozen_exploratory_markets", ["US", "EUROPE", "JAPAN"])]
    expl = _check_exploratory_runs(exploratory_runs, expected_expl)
    market_order = [str(x["name"]).upper() for x in _market_entries(cfg)]
    primary = [str(x["name"]).upper() for x in cfg.get("primary_markets", [])]
    reserve = [str(x["name"]).upper() for x in cfg.get("reserve_markets", [])]
    u_manifest = _read_json(Path(universe_manifest))
    market_freeze = u_manifest.get("markets", {})
    unavailable_at_freeze = {
        m: dict(market_freeze.get(m, {}))
        for m in market_order
        if str(market_freeze.get(m, {}).get("availability_status", "AVAILABLE")).upper() != "AVAILABLE"
    }
    unavailable_primary = [m for m in primary if m in unavailable_at_freeze]
    if unavailable_primary:
        raise RuntimeError(
            "H6 prospective initialization refuses unavailable primary markets: "
            + ", ".join(unavailable_primary)
        )
    unavailable_reserve = [m for m in reserve if m in unavailable_at_freeze]
    lock = {
        "created_utc": _utcnow(),
        "protocol_version": cfg.get("protocol_version"),
        "design_status": cfg.get("design_status"),
        "question": cfg.get("question"),
        "protocol_config_path": str(Path(protocol_config).resolve()),
        "protocol_config_sha256": _sha256_file(Path(protocol_config)),
        "research_config_path": str(Path(research_config).resolve()),
        "research_config_sha256": _sha256_file(Path(research_config)),
        "universe_csv_path": str(Path(universe_csv).resolve()),
        "universe_csv_sha256": _sha256_file(Path(universe_csv)),
        "universe_manifest_path": str(Path(universe_manifest).resolve()),
        "universe_manifest_sha256": _sha256_file(Path(universe_manifest)),
        "h6_definition_config_path": str(Path(h6_definition_config).resolve()),
        "h6_definition_config_sha256": _sha256_file(Path(h6_definition_config)),
        "locked_source_sha256": _locked_source_hashes(cfg),
        "exploratory_runs_frozen_not_in_primary": expl,
        "primary_market_order": primary,
        "reserve_market_order": reserve,
        "full_market_order": market_order,
        "available_market_order": [m for m in market_order if m not in unavailable_at_freeze],
        "unavailable_reserve_markets_at_freeze": unavailable_reserve,
        "unavailable_market_audit_at_freeze": unavailable_at_freeze,
        "stopping_rule": cfg.get("stopping_rule", {}),
        "primary_model": cfg.get("primary_model", {}),
        "meta_analytic_robustness": cfg.get("meta_analytic_robustness", {}),
        "secondary_family": cfg.get("secondary_family", {}),
        "blind": cfg.get("blind", {}),
        "universe_snapshot_limitation": "Current-listed Yahoo screener candidate sets are frozen prospectively now, but historical analysis remains subject to current-listing/survivorship selection; this protocol does not claim point-in-time constituent reconstruction.",
        "key_info_public": {"public_key_sha256": key_info["public_key_sha256"], "public_key_bits": key_info["public_key_bits"]},
    }
    _write_json(root / "H6P_protocol_lock.json", lock)
    reg = {
        "created_utc": _utcnow(),
        "updated_utc": _utcnow(),
        "protocol_lock_sha256": _sha256_file(root / "H6P_protocol_lock.json"),
        "status": "BLINDED_COLLECTING",
        "markets": {
            m: (
                {
                    "status": "unavailable_at_freeze",
                    "reason": unavailable_at_freeze[m].get("reason", "universe unavailable at freeze"),
                    "candidate_count": unavailable_at_freeze[m].get("candidate_count", 0),
                }
                if m in unavailable_at_freeze else {"status": "pending"}
            )
            for m in market_order
        },
        "eligible_pairs_total": 0,
        "successful_markets": 0,
        "stop_reached": False,
        "stop_reached_after_market": None,
        "unblinded": False,
    }
    _write_json(_registry_path(root), reg)
    _append_audit(root, "INIT", {
        "protocol_lock_sha256": reg["protocol_lock_sha256"],
        "public_key_sha256": key_info["public_key_sha256"],
        "market_order": market_order,
        "unavailable_reserve_markets_at_freeze": unavailable_reserve,
    })
    return protocol_status(root)


def _stopping_state(reg: dict, lock: dict) -> dict:
    stop = lock.get("stopping_rule", {})
    min_markets = int(stop.get("minimum_successful_new_markets", 8))
    min_pairs = int(stop.get("minimum_eligible_pairs", 80))
    successful = [m for m, x in reg["markets"].items() if x.get("status") == "collected"]
    attempted = [
        m for m, x in reg["markets"].items()
        if x.get("status") in {"collected", "excluded", "unavailable_at_freeze"}
    ]
    all_order = list(lock.get("full_market_order", []))
    target = len(successful) >= min_markets and int(reg.get("eligible_pairs_total", 0)) >= min_pairs
    exhausted = len(attempted) == len(all_order)
    return {
        "minimum_successful_new_markets": min_markets,
        "minimum_eligible_pairs": min_pairs,
        "successful_markets": len(successful),
        "eligible_pairs_total": int(reg.get("eligible_pairs_total", 0)),
        "target_reached": bool(target),
        "all_prespecified_markets_exhausted": bool(exhausted),
        "underpowered_final_possible": bool(exhausted and not target),
    }


def _next_market(reg: dict, lock: dict) -> str | None:
    state = _stopping_state(reg, lock)
    if state["target_reached"]:
        return None
    for m in lock.get("full_market_order", []):
        if reg["markets"][m].get("status") == "pending":
            return m
    return None


def protocol_status(root_dir: str | Path) -> dict:
    root, reg = _load_registry(root_dir)
    lock = _read_json(root / "H6P_protocol_lock.json")
    state = _stopping_state(reg, lock)
    next_market = _next_market(reg, lock)
    market_cfg = _market_map(yaml.safe_load(Path(lock["protocol_config_path"]).read_text(encoding="utf-8-sig")).get("h6_prospective", yaml.safe_load(Path(lock["protocol_config_path"]).read_text(encoding="utf-8-sig"))))
    next_spec = market_cfg.get(next_market) if next_market else None
    return {
        "status": reg.get("status"),
        **state,
        "next_market": next_market,
        "next_benchmark": next_spec.get("benchmark") if next_spec else None,
        "stop_reached_after_market": reg.get("stop_reached_after_market"),
        "unblinded": bool(reg.get("unblinded", False)),
        "market_status": {m: x.get("status") for m, x in reg["markets"].items()},
        "unavailable_at_freeze": [m for m, x in reg["markets"].items() if x.get("status") == "unavailable_at_freeze"],
        "note": "No beta, p-value, coefficient sign, nonlinear coefficient, or interaction coefficient is computed/revealed during collection. Reserve markets unavailable at the universe-freeze step are skipped permanently and remain in the audit trail.",
    }


def next_market_command(root_dir: str | Path) -> dict:
    root, reg = _load_registry(root_dir)
    lock = _read_json(root / "H6P_protocol_lock.json")
    m = _next_market(reg, lock)
    if m is None:
        return {"next_market": None, "message": "Stopping rule reached or all pre-specified markets exhausted."}
    run_dir = f"runs/h6_prospective_markets/{m.lower()}"
    return {
        "next_market": m,
        "command": (
            f"vpsh run `\n"
            f"  --config \"{lock['research_config_path']}\" `\n"
            f"  --universe \"{lock['universe_csv_path']}\" `\n"
            f"  --market {m} `\n"
            f"  --out {run_dir}"
        ),
        "run_dir": run_dir,
    }


def _h6_pair_payload(run_dir: Path, research_config: Path, h6_config: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rcfg = yaml.safe_load(research_config.read_text(encoding="utf-8-sig"))
    hcfg_all = yaml.safe_load(h6_config.read_text(encoding="utf-8-sig"))
    hcfg = hcfg_all.get("h6", hcfg_all)
    run = h6v2._load_run(run_dir, rcfg, hcfg)
    rows, excl, _, _ = h6v2._pair_rows_for_run(run, hcfg)
    pairs = pd.DataFrame(rows)
    exclusions = pd.DataFrame(excl)
    potential = max(0, len(h6v2._valid_event_ids(run)) - 1)
    public = {
        "market": run.market,
        "eligible_pairs": int(len(pairs)),
        "potential_pairs": int(potential),
        "n_exclusions": int(len(exclusions)),
        "exclusion_reason_counts": (
            {str(k): int(v) for k, v in exclusions["reason"].value_counts().to_dict().items()}
            if len(exclusions) and "reason" in exclusions else {}
        ),
    }
    return pairs, exclusions, public


def collect_market(root_dir: str | Path, run_dir: str | Path) -> dict:
    root, reg = _load_registry(root_dir)
    lock = _read_json(root / "H6P_protocol_lock.json")
    state_before = _stopping_state(reg, lock)
    if state_before["target_reached"]:
        raise RuntimeError("stopping rule already reached; adding further markets is forbidden")
    expected = _next_market(reg, lock)
    if expected is None:
        raise RuntimeError("no pre-specified market remains to collect")
    run_dir = Path(run_dir)
    summary = _read_json(run_dir / "summary.json")
    market = str(summary["market"]).upper()
    if market != expected:
        raise RuntimeError(f"fixed-order protocol expects {expected}, but supplied run is {market}")
    hashes_now = _source_artifact_hashes(run_dir)
    pairs, exclusions, public = _h6_pair_payload(
        run_dir,
        Path(lock["research_config_path"]),
        Path(lock["h6_definition_config_path"]),
    )
    if len(pairs) == 0:
        raise RuntimeError(f"{market}: zero eligible H6 pairs; use exclude-market with an objective reason if this run is unusable")
    # Sensitive values are never written in clear during collection.
    payload_obj = {
        "market": market,
        "collected_utc": _utcnow(),
        "pairs": json.loads(pairs.to_json(orient="records", date_format="iso")),
        "source_artifact_hashes": hashes_now,
    }
    raw = _canonical_bytes(payload_obj)
    aad = f"H6P|{reg['protocol_lock_sha256']}|{market}".encode()
    container = _encrypt_payload(root / "H6P_public_key.pem", raw, aad)
    enc_path = root / "encrypted" / f"{market}.h6p.enc.json"
    _write_json(enc_path, container)
    audit = {
        **public,
        "run_dir": str(run_dir.resolve()),
        "source_artifact_hashes": hashes_now,
        "encrypted_payload_sha256": _sha256_file(enc_path),
        "sensitive_results_revealed": False,
    }
    _write_json(root / "market_audit" / f"{market}.json", audit)
    reg["markets"][market] = {
        "status": "collected",
        "eligible_pairs": public["eligible_pairs"],
        "potential_pairs": public["potential_pairs"],
        "run_dir": str(run_dir.resolve()),
        "audit_sha256": _sha256_file(root / "market_audit" / f"{market}.json"),
        "encrypted_payload_sha256": _sha256_file(enc_path),
    }
    reg["eligible_pairs_total"] = int(reg.get("eligible_pairs_total", 0)) + int(public["eligible_pairs"])
    reg["successful_markets"] = int(reg.get("successful_markets", 0)) + 1
    after = _stopping_state(reg, lock)
    if after["target_reached"]:
        reg["stop_reached"] = True
        reg["stop_reached_after_market"] = market
        reg["status"] = "BLINDED_STOP_REACHED"
    _save_registry(root, reg, "COLLECT_MARKET", {**public, "market": market, "stop_reached": after["target_reached"]})
    return protocol_status(root)


def exclude_market(root_dir: str | Path, market: str, reason: str, evidence_file: str | Path | None = None) -> dict:
    root, reg = _load_registry(root_dir)
    lock = _read_json(root / "H6P_protocol_lock.json")
    if _stopping_state(reg, lock)["target_reached"]:
        raise RuntimeError("stopping rule already reached; exclusions/additions are closed")
    expected = _next_market(reg, lock)
    market = str(market).upper()
    if market != expected:
        raise RuntimeError(f"fixed-order protocol expects {expected}; cannot exclude {market} out of order")
    ev_hash = _sha256_file(Path(evidence_file)) if evidence_file else None
    reg["markets"][market] = {
        "status": "excluded",
        "reason": str(reason),
        "evidence_file": str(Path(evidence_file).resolve()) if evidence_file else None,
        "evidence_sha256": ev_hash,
    }
    _save_registry(root, reg, "EXCLUDE_MARKET", {"market": market, "reason": reason, "evidence_sha256": ev_hash})
    return protocol_status(root)


# ---------------------------------------------------------------------------
# Prospective estimators (called ONLY at unblinding)
# ---------------------------------------------------------------------------

def _safe_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(x)
    return (x - mu) / sd


def _prepare_standardized(df: pd.DataFrame) -> pd.DataFrame:
    need = ["market", "C_recovery", "D_shock_next", "deltaS_next", "log1p_sessions_recovery_to_next_peak"]
    use = df.dropna(subset=need).copy()
    out = []
    for market, g in use.groupby("market", sort=True):
        g = g.sort_values("next_peak_date").copy()
        g["C_z"] = _safe_z(g["C_recovery"].to_numpy(float))
        g["D_z"] = _safe_z(g["D_shock_next"].to_numpy(float))
        g["deltaS_z"] = _safe_z(g["deltaS_next"].to_numpy(float))
        g["logage_z"] = _safe_z(g["log1p_sessions_recovery_to_next_peak"].to_numpy(float))
        g["C2_centered"] = g["C_z"] ** 2 - float(np.mean(g["C_z"] ** 2))
        g["CxS"] = g["C_z"] * g["deltaS_z"]
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


@dataclass
class MixedFit:
    beta: np.ndarray
    fixed_names: list[str]
    G: np.ndarray
    sigma2: float
    reml_nll: float
    success: bool
    message: str
    cov_fixed_conditional: np.ndarray


def _build_xy_groups(df: pd.DataFrame, fixed_terms: list[str]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]:
    # Fixed intercept + terms; random intercept + random C_z.
    names = ["Intercept"] + list(fixed_terms)
    Xs, ys, Zs = [], [], []
    for _, g in df.groupby("market", sort=True):
        X = np.column_stack([np.ones(len(g))] + [g[t].to_numpy(float) for t in fixed_terms])
        y = g["D_z"].to_numpy(float)
        Z = np.column_stack([np.ones(len(g)), g["C_z"].to_numpy(float)])
        Xs.append(X); ys.append(y); Zs.append(Z)
    return Xs, ys, Zs, names


def _mixed_reml_objective(q: np.ndarray, Xs: list[np.ndarray], ys: list[np.ndarray], Zs: list[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray, float, np.ndarray]:
    # q = log(sigma), log(L11), L21, log(L22); G = L L'.
    sigma2 = float(np.exp(2.0 * q[0]))
    L = np.array([[np.exp(q[1]), 0.0], [q[2], np.exp(q[3])]], float)
    G = L @ L.T
    p = Xs[0].shape[1]
    A = np.zeros((p, p), float)
    b = np.zeros(p, float)
    logdetV = 0.0
    n = 0
    invs = []
    for X, y, Z in zip(Xs, ys, Zs):
        V = Z @ G @ Z.T + sigma2 * np.eye(len(y))
        sign, ld = np.linalg.slogdet(V)
        if sign <= 0 or not np.isfinite(ld):
            return 1e100, np.full(p, np.nan), G, sigma2, np.full((p,p), np.nan)
        Vi = np.linalg.pinv(V)
        invs.append(Vi)
        A += X.T @ Vi @ X
        b += X.T @ Vi @ y
        logdetV += ld
        n += len(y)
    Ainv = np.linalg.pinv(A)
    beta = Ainv @ b
    rss = 0.0
    for X, y, Vi in zip(Xs, ys, invs):
        r = y - X @ beta
        rss += float(r.T @ Vi @ r)
    signA, logdetA = np.linalg.slogdet(A)
    if signA <= 0 or not np.isfinite(logdetA):
        return 1e100, beta, G, sigma2, Ainv
    nll = 0.5 * (logdetV + logdetA + rss + max(1, n - p) * math.log(2.0 * math.pi))
    return float(nll), beta, G, sigma2, Ainv


def _fit_mixed_reml(df: pd.DataFrame, fixed_terms: list[str]) -> MixedFit:
    Xs, ys, Zs, names = _build_xy_groups(df, fixed_terms)
    if len(Xs) < 3:
        raise RuntimeError("hierarchical H6 requires at least 3 markets")
    starts = [
        np.array([-0.2, -1.0, 0.0, -1.0]),
        np.array([-0.5, -0.5, 0.0, -0.5]),
        np.array([0.0, -1.5, 0.1, -1.5]),
        np.array([-0.2, -1.0, -0.1, -0.5]),
    ]
    best = None
    fun = lambda q: _mixed_reml_objective(q, Xs, ys, Zs)[0]
    bounds = [(-6, 3), (-6, 2), (-3, 3), (-6, 2)]
    for s in starts:
        r = optimize.minimize(fun, s, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000, "ftol": 1e-12})
        if best is None or float(r.fun) < float(best.fun):
            best = r
    nll, beta, G, sigma2, Ainv = _mixed_reml_objective(best.x, Xs, ys, Zs)
    return MixedFit(beta=beta, fixed_names=names, G=G, sigma2=sigma2, reml_nll=nll,
                    success=bool(best.success), message=str(best.message), cov_fixed_conditional=Ainv)


def _jackknife_market_beta(df: pd.DataFrame, fixed_terms: list[str], parameter: str) -> tuple[float, float, list[float]]:
    full = _fit_mixed_reml(df, fixed_terms)
    j = full.fixed_names.index(parameter)
    theta = float(full.beta[j])
    vals = []
    markets = sorted(df.market.astype(str).unique())
    for m in markets:
        d = df[df.market.astype(str) != m]
        try:
            f = _fit_mixed_reml(d, fixed_terms)
            vals.append(float(f.beta[f.fixed_names.index(parameter)]))
        except Exception:
            vals.append(np.nan)
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return theta, np.nan, vals
    mean = float(np.mean(v))
    se = float(np.sqrt((len(v) - 1) / len(v) * np.sum((v - mean) ** 2)))
    return theta, se, vals


def _parameter_result(df: pd.DataFrame, fixed_terms: list[str], parameter: str, alternative: str) -> dict:
    fit = _fit_mixed_reml(df, fixed_terms)
    j = fit.fixed_names.index(parameter)
    theta, se_jack, loo = _jackknife_market_beta(df, fixed_terms, parameter)
    M = int(df.market.nunique())
    t = theta / se_jack if np.isfinite(se_jack) and se_jack > 0 else np.nan
    if alternative == "greater":
        p = float(stats.t.sf(t, df=max(1, M - 1))) if np.isfinite(t) else np.nan
    elif alternative == "less":
        p = float(stats.t.cdf(t, df=max(1, M - 1))) if np.isfinite(t) else np.nan
    else:
        p = float(2 * stats.t.sf(abs(t), df=max(1, M - 1))) if np.isfinite(t) else np.nan
    corr = float(fit.G[0,1] / np.sqrt(max(fit.G[0,0] * fit.G[1,1], 1e-18)))
    return {
        "fixed_terms": fixed_terms,
        "parameter": parameter,
        "estimate": theta,
        "conditional_se": float(np.sqrt(max(fit.cov_fixed_conditional[j,j], 0.0))),
        "market_jackknife_se": se_jack,
        "t_market_jackknife": t,
        "df_market": M - 1,
        "p_value": p,
        "alternative": alternative,
        "n_pairs": int(len(df)),
        "n_markets": M,
        "random_intercept_sd": float(np.sqrt(max(fit.G[0,0], 0.0))),
        "random_slope_C_sd": float(np.sqrt(max(fit.G[1,1], 0.0))),
        "random_intercept_slope_corr": corr,
        "residual_sd": float(np.sqrt(max(fit.sigma2, 0.0))),
        "reml_nll": fit.reml_nll,
        "optimizer_success": fit.success,
        "optimizer_message": fit.message,
        "leave_one_market_out_estimates": loo,
    }


def _hc3_slope(g: pd.DataFrame) -> tuple[float, float, int]:
    # Per-market standardized partial slope C_z after controls.
    X = np.column_stack([
        np.ones(len(g)),
        g["C_z"].to_numpy(float),
        g["deltaS_z"].to_numpy(float),
        g["logage_z"].to_numpy(float),
    ])
    y = g["D_z"].to_numpy(float)
    n, p = X.shape
    if n <= p:
        return np.nan, np.nan, n - p
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    r = y - X @ b
    h = np.sum((X @ XtX) * X, axis=1)
    adj = r / np.maximum(1-h, 1e-8)
    cov = XtX @ (X.T @ ((adj*adj)[:,None] * X)) @ XtX
    return float(b[1]), float(max(cov[1,1], 0.0)), n - p


def _meta_reml(df: pd.DataFrame) -> dict:
    rows = []
    for m, g in df.groupby("market", sort=True):
        b, v, dfr = _hc3_slope(g)
        if np.isfinite(b) and np.isfinite(v) and v > 0 and dfr >= 1:
            rows.append((str(m), b, v, len(g)))
    if len(rows) < 3:
        return {"status": "not_estimable", "reason": "fewer than 3 markets have estimable within-market slopes"}
    b = np.asarray([x[1] for x in rows], float)
    v = np.asarray([x[2] for x in rows], float)
    k = len(b)
    def nll(logtau):
        tau2 = float(np.exp(2*logtau))
        w = 1.0/(v+tau2)
        mu = float(np.sum(w*b)/np.sum(w))
        # Restricted likelihood for scalar random-effects meta-analysis.
        return 0.5*(np.sum(np.log(v+tau2)) + np.log(np.sum(w)) + np.sum(w*(b-mu)**2))
    opt = optimize.minimize_scalar(nll, bounds=(-12, 3), method="bounded")
    tau2 = float(np.exp(2*opt.x))
    w = 1.0/(v+tau2)
    mu = float(np.sum(w*b)/np.sum(w))
    q = float(np.sum(w*(b-mu)**2)/max(1,k-1))
    # Modified Hartung-Knapp: never allow q<1 to make SE anti-conservative.
    se_hk = float(np.sqrt(max(q,1.0)/np.sum(w)))
    t = mu/se_hk if se_hk>0 else np.nan
    p_pos = float(stats.t.sf(t, df=k-1)) if np.isfinite(t) else np.nan
    ci = [float(mu-stats.t.ppf(.975,k-1)*se_hk), float(mu+stats.t.ppf(.975,k-1)*se_hk)]
    return {
        "status": "ok",
        "markets_used": [x[0] for x in rows],
        "market_slopes": {x[0]: x[1] for x in rows},
        "market_slope_variances_HC3": {x[0]: x[2] for x in rows},
        "global_beta_REML": mu,
        "tau_beta": float(np.sqrt(tau2)),
        "hartung_knapp_se_modified": se_hk,
        "t_HK": t,
        "df": k-1,
        "p_positive_HK": p_pos,
        "ci95_HK": ci,
    }


def _holm(pvals: dict[str, float], alpha: float) -> dict:
    valid = [(k,float(v)) for k,v in pvals.items() if np.isfinite(v)]
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    out = {k: {"raw_p": float(v), "holm_p": np.nan, "pass": False} for k,v in pvals.items()}
    running = 0.0
    for i,(k,p) in enumerate(valid):
        adj = min(1.0, (m-i)*p)
        running = max(running, adj)
        out[k] = {"raw_p": p, "holm_p": running, "pass": bool(running < alpha)}
    return out


def _fit_all_unblinded(df_raw: pd.DataFrame, cfg: dict, underpowered: bool) -> dict:
    df = _prepare_standardized(df_raw)
    if df.empty:
        raise RuntimeError("no complete H6 prospective pairs after decrypting payloads")
    primary_terms = ["C_z", "deltaS_z", "logage_z"]
    primary = _parameter_result(df, primary_terms, "C_z", "greater")
    meta = _meta_reml(df)

    nonlinear_terms = ["C_z", "C2_centered", "deltaS_z", "logage_z"]
    nonlinear = _parameter_result(df, nonlinear_terms, "C2_centered", "two_sided")
    interact_terms = ["C_z", "deltaS_z", "CxS", "logage_z"]
    interaction = _parameter_result(df, interact_terms, "CxS", "greater")
    holm_alpha = float(cfg.get("secondary_family", {}).get("holm_alpha", 0.05))
    holm = _holm({"nonlinear": nonlinear["p_value"], "scar_x_shock": interaction["p_value"]}, holm_alpha)
    alpha = float(cfg.get("primary_model", {}).get("alpha", 0.05))
    primary_pass = bool(primary["estimate"] > 0 and np.isfinite(primary["p_value"]) and primary["p_value"] < alpha and not underpowered)
    return {
        "design_status": cfg.get("design_status"),
        "n_pairs": int(len(df)),
        "n_markets": int(df.market.nunique()),
        "pairs_by_market": {str(k): int(v) for k,v in df.groupby("market").size().to_dict().items()},
        "primary_H6_plus": {
            **primary,
            "hypothesis": "global beta > 0",
            "pass": primary_pass,
            "confirmatory_interpretation": (
                "SUPPORTED: unresolved structural hysteresis is associated with greater next-shock network susceptibility"
                if primary_pass else "NOT SUPPORTED under the pre-registered prospective rule"
            ),
        },
        "meta_analytic_robustness": meta,
        "secondary_nonlinearity": nonlinear,
        "secondary_scar_x_shock_interaction": interaction,
        "secondary_Holm": holm,
        "underpowered_final": bool(underpowered),
        "multiplicity_policy": "The linear H6+ beta is the sole primary endpoint. Nonlinearity and scar×shock interaction are a two-test secondary family with Holm correction and cannot rescue the primary endpoint.",
    }


def unblind_protocol(root_dir: str | Path, private_key: str | Path, allow_underpowered_final: bool = False) -> dict:
    root, reg = _load_registry(root_dir)
    lock = _read_json(root / "H6P_protocol_lock.json")
    if reg.get("unblinded"):
        return _read_json(root / "H6P_summary.json")
    state = _stopping_state(reg, lock)
    underpowered = False
    if not state["target_reached"]:
        if not (allow_underpowered_final and state["all_prespecified_markets_exhausted"]):
            raise RuntimeError(
                "blind cannot be lifted yet: stopping target not reached. "
                "Continue the fixed market order. If all pre-specified markets are exhausted below target, "
                "use --allow-underpowered-final; the result will be permanently labelled UNDERPOWERED_FINAL."
            )
        underpowered = True
    private_key = Path(private_key)
    # Verify private/public pair by deriving the public key hash.
    _require_crypto()
    prv = serialization.load_pem_private_key(private_key.read_bytes(), password=None)
    pub_pem = prv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    if _sha256_bytes(pub_pem) != lock["key_info_public"]["public_key_sha256"]:
        raise RuntimeError("private key does not match the protocol public key")

    frames = []
    for m, st in reg["markets"].items():
        if st.get("status") != "collected":
            continue
        audit_path = root / "market_audit" / f"{m}.json"
        audit = _read_json(audit_path)
        # Verify run artifacts have not changed since blinded collection.
        run_dir = Path(st["run_dir"])
        current = _source_artifact_hashes(run_dir)
        if current != audit["source_artifact_hashes"]:
            raise RuntimeError(f"{m}: source run artifacts changed after blinded collection")
        enc_path = root / "encrypted" / f"{m}.h6p.enc.json"
        if _sha256_file(enc_path) != st["encrypted_payload_sha256"]:
            raise RuntimeError(f"{m}: encrypted payload changed after collection")
        container = _read_json(enc_path)
        raw = _decrypt_payload(private_key, container)
        obj = json.loads(raw)
        d = pd.DataFrame(obj["pairs"])
        if len(d) != int(audit["eligible_pairs"]):
            raise RuntimeError(f"{m}: decrypted pair count mismatch")
        frames.append(d)
    pairs = pd.concat(frames, ignore_index=True)
    # Explicitly exclude the frozen exploratory US/EUROPE/JAPAN even if a bad payload was injected.
    frozen = set(lock["exploratory_runs_frozen_not_in_primary"].keys())
    if any(str(x).upper() in frozen for x in pairs["market"]):
        raise RuntimeError("frozen exploratory market appeared in prospective payload; refusing analysis")

    protocol_cfg_all = yaml.safe_load(Path(lock["protocol_config_path"]).read_text(encoding="utf-8-sig"))
    cfg = protocol_cfg_all.get("h6_prospective", protocol_cfg_all)
    result = _fit_all_unblinded(pairs, cfg, underpowered=underpowered)
    pairs.to_csv(root / "H6P_unblinded_pair_dataset.csv", index=False)
    _write_json(root / "H6P_primary.json", result["primary_H6_plus"])
    _write_json(root / "H6P_meta_analytic_robustness.json", result["meta_analytic_robustness"])
    _write_json(root / "H6P_secondary.json", {
        "nonlinearity": result["secondary_nonlinearity"],
        "scar_x_shock": result["secondary_scar_x_shock_interaction"],
        "Holm": result["secondary_Holm"],
    })
    _write_json(root / "H6P_summary.json", result)
    report = [
        "# H6 Prospective Blinded Validation",
        "",
        f"Status: **{'UNDERPOWERED_FINAL' if underpowered else 'PROSPECTIVE_UNBLINDED'}**",
        f"New markets: **{result['n_markets']}**; eligible shock pairs: **{result['n_pairs']}**.",
        "",
        "## Primary H6+",
        f"Global standardized beta = **{result['primary_H6_plus']['estimate']:.6g}**; one-sided market-jackknife p = **{result['primary_H6_plus']['p_value']:.6g}**; PASS = **{result['primary_H6_plus']['pass']}**.",
        f"Random-slope heterogeneity SD = **{result['primary_H6_plus']['random_slope_C_sd']:.6g}**.",
        "",
        "## Pre-registered secondary family",
        f"Nonlinear C^2 estimate = **{result['secondary_nonlinearity']['estimate']:.6g}**, Holm p = **{result['secondary_Holm']['nonlinear']['holm_p']:.6g}**.",
        f"Scar×next-shock interaction estimate = **{result['secondary_scar_x_shock_interaction']['estimate']:.6g}**, Holm p = **{result['secondary_Holm']['scar_x_shock']['holm_p']:.6g}**.",
        "",
        "Frozen exploratory US/EUROPE/JAPAN were not included in these prospective estimates.",
        "Candidate universes were frozen from current-listed Yahoo screener results, so historical inference retains a survivorship/current-listing limitation.",
    ]
    (root / "H6P_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    reg["unblinded"] = True
    reg["status"] = "UNDERPOWERED_FINAL" if underpowered else "UNBLINDED_COMPLETE"
    _save_registry(root, reg, "UNBLIND", {
        "underpowered": underpowered,
        "n_markets": result["n_markets"],
        "n_pairs": result["n_pairs"],
        # This is the first audit entry allowed to record inferential output.
        "primary_pass": result["primary_H6_plus"]["pass"],
        "primary_beta": result["primary_H6_plus"]["estimate"],
        "primary_p": result["primary_H6_plus"]["p_value"],
    })
    return result


# ---------------------------------------------------------------------------
# Synthetic self-test for the hierarchical estimator + crypto round trip.
# ---------------------------------------------------------------------------

def self_test(seed: int = 20260816) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    true_beta = 0.32
    for m in range(10):
        bm = true_beta + rng.normal(0, 0.10)
        n = 12
        C = rng.normal(size=n)
        S = rng.normal(size=n)
        A = rng.normal(size=n)
        D = bm*C + 0.45*S + 0.15*A + rng.normal(0, 0.75, size=n)
        for i in range(n):
            rows.append({
                "market": f"M{m:02d}", "C_recovery": C[i], "D_shock_next": D[i],
                "deltaS_next": S[i], "log1p_sessions_recovery_to_next_peak": A[i],
                "next_peak_date": f"2020-01-{(i%28)+1:02d}",
            })
    df = _prepare_standardized(pd.DataFrame(rows))
    r = _parameter_result(df, ["C_z","deltaS_z","logage_z"], "C_z", "greater")
    # Crypto roundtrip with ephemeral in-memory-ish files under tempdir.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        info = _generate_keypair(td/"private.pem", td/"public.pem")
        msg = b"H6P blinded payload self test"
        cont = _encrypt_payload(td/"public.pem", msg, b"aad")
        got = _decrypt_payload(td/"private.pem", cont)
    return {
        "pass": bool(got == msg and r["estimate"] > 0 and np.isfinite(r["p_value"])),
        "hierarchical_beta": r["estimate"],
        "hierarchical_p_positive": r["p_value"],
        "random_slope_sd": r["random_slope_C_sd"],
        "crypto_public_key_sha256": info["public_key_sha256"],
    }
