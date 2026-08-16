from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

import vpsh.h6_prospective as hp
from vpsh.data import download_ohlcv, extract_field, select_balanced_assets


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(jsonable(obj), indent=2, allow_nan=True),
        encoding="utf-8",
    )


def require_strict_cleaner() -> dict:
    required = [
        "_screen_symbols",
        "_clean_market_candidates",
        "_symbol_exclusion_reason",
        "_market_entries",
    ]
    missing = [name for name in required if not hasattr(hp, name)]
    if missing:
        raise RuntimeError(
            "Installed vpsh.h6_prospective is too old for H7-R preflight v2. "
            f"Missing: {missing}. Apply the H6 prospective v1.4.3 strict-common-equity patch first."
        )

    guards = {
        "canada_preferred": hp._symbol_exclusion_reason("CANADA", "ENB-PY.TO", {}),
        "brazil_preferred": hp._symbol_exclusion_reason("BRAZIL", "BBDC4.SA", {}),
        "brazil_unit": hp._symbol_exclusion_reason("BRAZIL", "SANB11.SA", {}),
        "brazil_bdr": hp._symbol_exclusion_reason("BRAZIL", "AAPL34.SA", {}),
        "thailand_nvdr": hp._symbol_exclusion_reason("THAILAND", "DELTA-R.BK", {}),
        "thailand_foreign": hp._symbol_exclusion_reason("THAILAND", "KTB-F.BK", {}),
        "thailand_preferred": hp._symbol_exclusion_reason("THAILAND", "KTB-P.BK", {}),
    }
    expected = {
        "canada_preferred": "canada_preferred_share_symbol",
        "brazil_preferred": "brazil_preferred_share_symbol",
        "brazil_unit": "brazil_unit_symbol",
        "brazil_bdr": "brazil_bdr_symbol",
        "thailand_nvdr": "thailand_nvdr_symbol",
        "thailand_foreign": "thailand_foreign_share_symbol",
        "thailand_preferred": "thailand_preferred_share_symbol",
    }
    bad = {k: {"got": guards[k], "expected": expected[k]} for k in expected if guards[k] != expected[k]}
    if bad:
        raise RuntimeError(
            "Strict common-equity guards are not active in installed vpsh.h6_prospective. "
            f"Refusing contaminated capacity preflight. Mismatches: {bad}"
        )
    return guards


def load_protocol(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    return cfg.get("h6_prospective", cfg)


def history_gate(
    market: str,
    clean: pd.DataFrame,
    entry: dict,
    *,
    cache_root: Path,
    out_root: Path,
    start: str,
    end: str,
    coverage_start: str,
    coverage_end: str,
    min_coverage: float,
    min_assets: int,
    max_assets: int,
    chunk_size: int,
    retries: int,
    threads: int,
    pause: float,
    individual_retries: int,
) -> tuple[list[str], pd.DataFrame, dict]:
    tickers = clean["ticker"].astype(str).tolist()
    if not tickers:
        return [], pd.DataFrame(), {
            "status": "NO_CLEAN_TICKERS",
            "balanced_assets": 0,
        }

    market_cache = cache_root / market.lower()
    market_cache.mkdir(parents=True, exist_ok=True)
    audit_path = out_root / "download_audit" / f"{market.lower()}.csv"
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs = dict(
        tickers=tickers,
        start=start,
        end=end,
        cache_dir=market_cache,
        chunk_size=chunk_size,
        retries=retries,
        threads=threads,
        pause=pause,
        auto_adjust=True,
        repair=True,
    )

    # Use the richer downloader if installed, while remaining compatible with
    # older VPSH signatures.
    sig = inspect.signature(download_ohlcv)
    if "audit_path" in sig.parameters:
        kwargs["audit_path"] = audit_path
    if "strict_unresolved" in sig.parameters:
        kwargs["strict_unresolved"] = False
    if "individual_retries" in sig.parameters:
        kwargs["individual_retries"] = individual_retries

    raw = download_ohlcv(**kwargs)
    close = extract_field(raw, "Close").reindex(columns=tickers)
    volume = extract_field(raw, "Volume").reindex(columns=tickers)

    method = str(entry.get("selection_method", "coverage"))
    balanced = select_balanced_assets(
        close,
        volume,
        coverage_start,
        coverage_end,
        min_coverage=float(min_coverage),
        max_assets=int(max_assets),
        method=method,
    )

    # Independent row-level audit of the exact 2000-2014 coverage window.
    idx = pd.DatetimeIndex(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close = close.copy()
    close.index = idx
    sub = close.loc[
        (close.index >= pd.Timestamp(coverage_start))
        & (close.index <= pd.Timestamp(coverage_end))
    ].copy()

    n_calendar = int(len(sub))
    rows = []
    balanced_set = set(map(str, balanced))
    for ticker in tickers:
        s = pd.to_numeric(sub.get(ticker), errors="coerce") if ticker in sub else pd.Series(dtype=float)
        finite = s.replace([np.inf, -np.inf], np.nan).dropna()
        n = int(len(finite))
        cov = float(n / n_calendar) if n_calendar else 0.0
        rows.append({
            "market": market,
            "ticker": ticker,
            "coverage_rows": n,
            "coverage_calendar_rows": n_calendar,
            "coverage_fraction": cov,
            "first_valid": str(pd.Timestamp(finite.index.min()).date()) if n else None,
            "last_valid": str(pd.Timestamp(finite.index.max()).date()) if n else None,
            "passes_coverage_threshold": bool(cov >= float(min_coverage)),
            "selected_balanced": ticker in balanced_set,
        })

    details = pd.DataFrame(rows)
    return list(map(str, balanced)), details, {
        "status": "CAPACITY_PASS" if len(balanced) >= min_assets else "HISTORICAL_CAPACITY_FAIL",
        "balanced_assets": int(len(balanced)),
        "minimum_assets": int(min_assets),
        "min_coverage": float(min_coverage),
        "coverage_start": coverage_start,
        "coverage_end": coverage_end,
        "selection_method": method,
        "max_assets": int(max_assets),
        "download_audit": str(audit_path) if audit_path.exists() else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "H7-R capacity preflight v2: ranked Yahoo pool -> local exchange -> local issuer "
            "country -> strict common-equity guards -> issuer dedupe -> adaptive pool expansion "
            "-> 2000-2014 historical coverage -> >=20 balanced local equities."
        )
    )
    ap.add_argument("--protocol", default="config/h6_prospective.yaml")
    ap.add_argument("--out-json", default="runs/h7r_capacity_v2/H7R_capacity_preflight_v2.json")
    ap.add_argument("--out-summary-csv", default="data/h7r_capacity_v2_summary.csv")
    ap.add_argument("--out-clean-universe", default="data/h7r_capacity_v2_clean_universe.csv")
    ap.add_argument("--out-history-details", default="data/h7r_capacity_v2_history_details.csv")
    ap.add_argument("--out-exclusions", default="data/h7r_capacity_v2_exclusions.csv")
    ap.add_argument("--metadata-cache", default="data/h7r_capacity_v2_metadata_cache.jsonl")
    ap.add_argument("--history-cache-root", default="runs/h7r_capacity_v2/history_cache")

    ap.add_argument("--initial-pool", type=int, default=500)
    ap.add_argument("--pool-step", type=int, default=500)
    ap.add_argument("--max-pool", type=int, default=2500)
    ap.add_argument("--screen-page-size", type=int, default=250)
    ap.add_argument("--clean-target", type=int, default=225)

    ap.add_argument("--download-start", default="2000-01-03")
    ap.add_argument("--download-end", default="2015-01-10")
    ap.add_argument("--coverage-start", default="2000-01-03")
    ap.add_argument("--coverage-end", default="2014-12-31")
    ap.add_argument("--min-coverage", type=float, default=0.80)
    ap.add_argument("--min-assets", type=int, default=20)
    ap.add_argument("--max-assets", type=int, default=180)

    ap.add_argument("--screen-retries", type=int, default=3)
    ap.add_argument("--screen-backoff", type=float, default=1.0)
    ap.add_argument("--metadata-retries", type=int, default=2)
    ap.add_argument("--metadata-backoff", type=float, default=1.0)
    ap.add_argument("--metadata-workers", type=int, default=6)

    ap.add_argument("--download-chunk-size", type=int, default=40)
    ap.add_argument("--download-retries", type=int, default=3)
    ap.add_argument("--download-threads", type=int, default=8)
    ap.add_argument("--download-pause", type=float, default=1.0)
    ap.add_argument("--individual-retries", type=int, default=4)

    ap.add_argument(
        "--market",
        action="append",
        default=[],
        help="Optional market name(s) to test. Repeat --market. Default = all protocol markets.",
    )
    a = ap.parse_args()

    protocol_path = Path(a.protocol)
    if not protocol_path.exists():
        raise FileNotFoundError(protocol_path)

    guards = require_strict_cleaner()
    cfg = load_protocol(protocol_path)
    entries = [dict(x) for x in hp._market_entries(cfg)]
    wanted = {str(x).upper() for x in a.market}
    if wanted:
        entries = [x for x in entries if str(x["name"]).upper() in wanted]
        missing = wanted - {str(x["name"]).upper() for x in entries}
        if missing:
            raise KeyError(f"Requested markets not found in protocol: {sorted(missing)}")
    if not entries:
        raise RuntimeError("No markets to test.")

    snap = cfg.get("universe_snapshot", {})
    clean_cfg = cfg.get("universe_cleaning", {})
    policies = clean_cfg.get("market_policies", {})
    fallback_map = snap.get("exchange_fallbacks", {})

    sort_field = str(snap.get("sort_field", "intradaymarketcap"))
    sort_asc = bool(snap.get("sort_ascending", False))
    thailand_dr = clean_cfg.get(
        "thailand_dr_issuer_numbers",
        ["01", "03", "06", "13", "19", "80"],
    )

    out_root = Path(a.out_json).parent
    cache_root = Path(a.history_cache_root)
    metadata_cache = Path(a.metadata_cache)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata_cache.parent.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    clean_rows = []
    exclusion_rows = []
    history_rows = []
    market_details = {}

    for i, entry in enumerate(entries, 1):
        market = str(entry["name"]).upper()
        region = str(entry["region"]).lower()
        benchmark = str(entry.get("benchmark", ""))
        exchanges = list(entry.get("exchanges", fallback_map.get(region, [])) or [])

        print(f"\n[{i:02d}/{len(entries)}] {market} ({region})", flush=True)

        policy = dict(policies.get(market, {}))
        if not policy:
            row = {
                "market": market,
                "region": region,
                "benchmark": benchmark,
                "status": "POLICY_MISSING",
                "capacity_pass": False,
                "balanced_assets_2000_2014": 0,
            }
            summary_rows.append(row)
            market_details[market] = row
            print("  POLICY_MISSING: no explicit local exchange/country policy; refusing heuristic cleaning.")
            continue

        policy["region"] = region
        policy["thailand_dr_issuer_numbers"] = thailand_dr

        requested = int(a.initial_pool)
        pool_attempts = []
        final_raw = pd.DataFrame()
        final_clean = pd.DataFrame()
        final_excl = pd.DataFrame()
        final_clean_audit = {}
        screen_source = None
        screen_error = None

        while True:
            print(f"  Yahoo ranked pool requested={requested}", flush=True)
            try:
                syms, raw, screen_source = hp._screen_symbols(
                    region,
                    size=requested,
                    sort_field=sort_field,
                    sort_asc=sort_asc,
                    exchange_fallbacks=exchanges,
                    retries=int(a.screen_retries),
                    backoff_seconds=float(a.screen_backoff),
                    page_size=int(a.screen_page_size),
                )
            except Exception as exc:
                screen_error = f"{type(exc).__name__}: {exc}"
                break

            raw = raw.copy()
            raw["market"] = market
            raw["candidate_rank_raw"] = np.arange(1, len(raw) + 1)
            raw["snapshot_region"] = region
            raw["snapshot_source"] = screen_source
            policy["snapshot_source"] = screen_source

            clean, exdf, caudit = hp._clean_market_candidates(
                market,
                raw,
                policy,
                cache_path=metadata_cache,
                metadata_retries=int(a.metadata_retries),
                metadata_backoff=float(a.metadata_backoff),
                workers=int(a.metadata_workers),
                clean_target=int(a.clean_target),
            )

            pool_attempts.append({
                "requested_raw_candidates": int(requested),
                "returned_raw_candidates": int(len(raw)),
                "clean_local_common_equity_candidates": int(len(clean)),
                "excluded_total": int(len(exdf)),
                "screen_source": screen_source,
            })
            print(
                f"    raw={len(raw)} clean_local_common={len(clean)} excluded={len(exdf)}",
                flush=True,
            )

            final_raw = raw
            final_clean = clean
            final_excl = exdf
            final_clean_audit = caudit

            if len(clean) >= int(a.clean_target):
                break
            if len(raw) < requested:
                print("    Yahoo ranked pool exhausted before requested depth.", flush=True)
                break
            if requested >= int(a.max_pool):
                break
            nxt = min(int(a.max_pool), requested + int(a.pool_step))
            if nxt <= requested:
                break
            print(f"    expanding {requested} -> {nxt}", flush=True)
            requested = nxt

        if screen_error is not None:
            row = {
                "market": market,
                "region": region,
                "benchmark": benchmark,
                "status": "SCREEN_FAILED",
                "capacity_pass": False,
                "balanced_assets_2000_2014": 0,
                "error": screen_error,
            }
            summary_rows.append(row)
            market_details[market] = {
                **row,
                "candidate_pool_attempts": pool_attempts,
            }
            print(f"  SCREEN_FAILED: {screen_error}", flush=True)
            continue

        if not final_clean.empty:
            c = final_clean.copy()
            c["capacity_preflight_only"] = True
            clean_rows.append(c)
        if not final_excl.empty:
            exclusion_rows.append(final_excl.copy())

        try:
            balanced, hist_detail, hist_summary = history_gate(
                market,
                final_clean,
                entry,
                cache_root=cache_root,
                out_root=out_root,
                start=a.download_start,
                end=a.download_end,
                coverage_start=a.coverage_start,
                coverage_end=a.coverage_end,
                min_coverage=float(a.min_coverage),
                min_assets=int(a.min_assets),
                max_assets=int(a.max_assets),
                chunk_size=int(a.download_chunk_size),
                retries=int(a.download_retries),
                threads=int(a.download_threads),
                pause=float(a.download_pause),
                individual_retries=int(a.individual_retries),
            )
            if not hist_detail.empty:
                history_rows.append(hist_detail)
            status = hist_summary["status"]
        except Exception as exc:
            balanced = []
            hist_summary = {
                "status": "HISTORY_DOWNLOAD_OR_SELECTION_ERROR",
                "balanced_assets": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
            status = hist_summary["status"]

        capacity_pass = len(balanced) >= int(a.min_assets)
        row = {
            "market": market,
            "region": region,
            "benchmark": benchmark,
            "status": status,
            "capacity_pass": bool(capacity_pass),
            "raw_candidates_final": int(len(final_raw)),
            "clean_local_common_candidates": int(len(final_clean)),
            "balanced_assets_2000_2014": int(len(balanced)),
            "minimum_assets": int(a.min_assets),
            "minimum_coverage": float(a.min_coverage),
            "screen_source": screen_source,
        }
        summary_rows.append(row)
        market_details[market] = {
            **row,
            "allowed_exchanges": policy.get("allowed_exchanges", []),
            "issuer_country_allowlist": policy.get("issuer_country_allowlist", []),
            "cleaning_audit": final_clean_audit,
            "candidate_pool_attempts": pool_attempts,
            "historical_capacity": hist_summary,
            "balanced_tickers": balanced,
            "first_10_clean": final_clean.get("ticker", pd.Series(dtype=str)).head(10).tolist(),
        }
        print(
            f"  RESULT: clean={len(final_clean)} balanced_2000_2014={len(balanced)} "
            f"need>={a.min_assets} pass={capacity_pass}",
            flush=True,
        )

    summary_df = pd.DataFrame(summary_rows)
    clean_df = (
        pd.concat(clean_rows, ignore_index=True, sort=False)
        if clean_rows else pd.DataFrame(columns=["market", "ticker"])
    )
    exclusions_df = (
        pd.concat(exclusion_rows, ignore_index=True, sort=False)
        if exclusion_rows else pd.DataFrame(columns=["market", "ticker", "reason", "stage"])
    )
    history_df = (
        pd.concat(history_rows, ignore_index=True, sort=False)
        if history_rows else pd.DataFrame()
    )

    out_summary = Path(a.out_summary_csv)
    out_clean = Path(a.out_clean_universe)
    out_hist = Path(a.out_history_details)
    out_excl = Path(a.out_exclusions)
    for p in (out_summary, out_clean, out_hist, out_excl):
        p.parent.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(out_summary, index=False)
    clean_df.to_csv(out_clean, index=False)
    history_df.to_csv(out_hist, index=False)
    exclusions_df.to_csv(out_excl, index=False)

    passed = summary_df.loc[
        summary_df.get("capacity_pass", pd.Series(dtype=bool)).fillna(False),
        "market",
    ].astype(str).tolist()

    result = {
        "status": "H7R_CAPACITY_PREFLIGHT_V2_COMPLETE",
        "design_role": "outcome_blind_capacity_check_only_not_H7R_inference",
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "h6_cleaner_source": str(Path(hp.__file__).resolve()),
        "h6_cleaner_source_sha256": sha256_file(Path(hp.__file__).resolve()),
        "strict_common_equity_guard_selfcheck": guards,
        "sequence": [
            "Yahoo ranked pool starting at 500",
            "local exchange filtering",
            "local issuer-country filtering",
            "strict common-equity instrument guards",
            "issuer deduplication",
            "adaptive ranked-pool expansion 500 -> 1000 -> 1500 ... up to max",
            "Yahoo/VPSH OHLCV acquisition with individual recovery where supported",
            "balanced-asset selection over 2000-01-03 through 2014-12-31",
            "capacity PASS iff balanced local common equities >= minimum_assets",
        ],
        "parameters": {
            "initial_pool": int(a.initial_pool),
            "pool_step": int(a.pool_step),
            "max_pool": int(a.max_pool),
            "clean_target": int(a.clean_target),
            "download_start": a.download_start,
            "download_end": a.download_end,
            "coverage_start": a.coverage_start,
            "coverage_end": a.coverage_end,
            "min_coverage": float(a.min_coverage),
            "min_assets": int(a.min_assets),
            "max_assets": int(a.max_assets),
        },
        "markets_tested": int(len(summary_df)),
        "capacity_pass_count": int(len(passed)),
        "capacity_pass_markets": passed,
        "capacity_fail_count": int(len(summary_df) - len(passed)),
        "can_reach_80_distinct_markets_from_this_protocol": bool(len(passed) >= 80),
        "important_note": (
            "This preflight uses only markets with explicit local exchange/country policies in the supplied "
            "protocol. POLICY_MISSING markets are not guessed. The clean-universe CSV is a capacity artifact, "
            "not a frozen H7-R confirmatory universe."
        ),
        "outputs": {
            "summary_csv": str(out_summary),
            "clean_universe_csv": str(out_clean),
            "history_details_csv": str(out_hist),
            "exclusions_csv": str(out_excl),
            "metadata_cache_jsonl": str(metadata_cache),
            "history_cache_root": str(cache_root),
        },
        "markets": market_details,
    }
    write_json(Path(a.out_json), result)

    print("\n=== H7-R CAPACITY PREFLIGHT V2 ===")
    print(json.dumps({
        "status": result["status"],
        "markets_tested": result["markets_tested"],
        "capacity_pass_count": result["capacity_pass_count"],
        "capacity_pass_markets": result["capacity_pass_markets"],
        "can_reach_80_distinct_markets_from_this_protocol": result["can_reach_80_distinct_markets_from_this_protocol"],
        "out_json": a.out_json,
    }, indent=2))


if __name__ == "__main__":
    main()
