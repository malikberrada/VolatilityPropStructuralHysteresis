from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from .runtime import get_logger, progress

FIELDS=("Open","High","Low","Close","Volume")


def _normalize_calendar_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Yahoo daily bars to one tz-naive trading-calendar index.

    yfinance mass downloads and Ticker.history can disagree on timezone
    metadata for the same daily market data (e.g. naive vs Asia/Tokyo-aware).
    For daily bars we preserve the exchange-local calendar date and remove only
    timezone metadata; we do *not* convert to UTC, which could shift Tokyo dates
    to the previous UTC calendar day.
    """
    if df is None or df.empty:
        return df
    out=df.copy()
    idx=pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx=idx.tz_localize(None)
    idx.name=getattr(out.index,"name",None)
    out.index=idx
    out=out.loc[~out.index.isna()]
    out=out.loc[~out.index.duplicated(keep="last")].sort_index()
    return out


def load_universe(path: str | Path, market: str) -> list[str]:
    df=pd.read_csv(path)
    need={"market","ticker"}
    if not need.issubset(df.columns): raise ValueError(f"universe CSV must contain {sorted(need)}")
    tickers=(df.loc[df.market.astype(str).str.upper()==market.upper(),"ticker"].astype(str).str.strip())
    tickers=[t.replace(".","-") if market.upper()=="US" else t for t in tickers if t]
    if not tickers: raise ValueError(f"no tickers for market={market}")
    return list(dict.fromkeys(tickers))


def _cache_key(tickers,start,end,auto_adjust,repair):
    s=json.dumps([sorted(tickers),str(start),str(end),auto_adjust,repair],separators=(",",":"))
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _normalize_download(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if df.empty: return _normalize_calendar_index(df)
    if not isinstance(df.columns,pd.MultiIndex):
        if len(tickers)!=1: raise ValueError("unexpected non-MultiIndex yfinance output")
        df.columns=pd.MultiIndex.from_product([df.columns,[tickers[0]]],names=["Price","Ticker"])
        return _normalize_calendar_index(df)
    # Normalize to (Price, Ticker), regardless of group_by behavior/version details.
    l0=set(map(str,df.columns.get_level_values(0))); l1=set(map(str,df.columns.get_level_values(1)))
    if "Close" in l0: return _normalize_calendar_index(df)
    if "Close" in l1:
        df=df.swaplevel(0,1,axis=1).sort_index(axis=1)
        return _normalize_calendar_index(df)
    raise ValueError("could not identify yfinance Price/Ticker MultiIndex levels")



def _ticker_close(panel: pd.DataFrame, ticker: str) -> pd.Series:
    """Return numeric Close series for one ticker, or an empty series."""
    if panel is None or panel.empty or not isinstance(panel.columns,pd.MultiIndex):
        return pd.Series(dtype=float)
    key=("Close",ticker)
    if key not in panel.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(panel[key],errors="coerce").replace([np.inf,-np.inf],np.nan)


def _missing_tickers(panel: pd.DataFrame, tickers: list[str]) -> list[str]:
    """Tickers with no usable Close observation in the returned Yahoo panel."""
    return [t for t in tickers if _ticker_close(panel,t).notna().sum()==0]


def _single_download(
    ticker: str, start: str, end: str | None, auto_adjust: bool, repair: bool,
    timeout: float=45.0,
) -> tuple[pd.DataFrame,str]:
    """Two independent yfinance paths for a single ticker.

    First use yf.download with threads disabled. If Yahoo/yfinance returns an
    empty symbol, fall back to Ticker.history. This is a data-acquisition
    retry only; it does not alter or impute prices.
    """
    # Path A: single-symbol yf.download, deliberately without mass-download threads.
    try:
        d=yf.download(
            [ticker],start=start,end=end,interval="1d",group_by="column",
            auto_adjust=auto_adjust,repair=repair,actions=False,
            threads=False,progress=False,keepna=True,timeout=timeout,
            multi_level_index=True,
        )
        d=_normalize_download(d,[ticker])
        keep=[c for c in d.columns if str(c[0]) in FIELDS]
        d=d.loc[:,keep].sort_index(axis=1)
        if ticker not in _missing_tickers(d,[ticker]):
            return d,"yf.download(single)"
    except Exception:
        pass

    # Path B: Ticker.history uses yfinance's per-ticker price-history path.
    h=yf.Ticker(ticker).history(
        start=start,end=end,interval="1d",auto_adjust=auto_adjust,
        repair=repair,actions=False,keepna=True,timeout=timeout,
        raise_errors=True,
    )
    h=_normalize_download(h,[ticker])
    keep=[c for c in h.columns if str(c[0]) in FIELDS]
    h=h.loc[:,keep].sort_index(axis=1)
    if ticker in _missing_tickers(h,[ticker]):
        raise RuntimeError(f"no usable Close observations for {ticker}")
    return h,"Ticker.history"


def download_ohlcv(
    tickers: list[str], start: str, end: str | None, cache_dir: str | Path,
    chunk_size: int=40, retries: int=5, threads: int=8, pause: float=2.0,
    auto_adjust: bool=True, repair: bool=True,
    audit_path: str | Path | None=None, strict_unresolved: bool=False,
    individual_retries: int=4,
) -> pd.DataFrame:
    """Chunked, cached Yahoo/yfinance download with symbol-level recovery.

    A yfinance mass download can return a non-empty DataFrame while individual
    symbols inside the batch contain no data. Each cached or newly downloaded
    chunk is therefore validated symbol-by-symbol. Missing symbols are retried
    individually using two yfinance access paths and exponential backoff.

    No price values are imputed. `strict_unresolved=True` aborts after the
    recovery pass if any requested ticker still has zero usable Close rows;
    this is intended for locked-confirmatory data acquisition.
    """
    cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
    pieces=[]
    logger=get_logger()
    starts=list(range(0,len(tickers),chunk_size))
    cache_hits=0
    recovered_sources: dict[str,str]={}
    retry_attempts: dict[str,int]={}

    for chunk_no,k in enumerate(progress(starts,total=len(starts),desc="yfinance OHLCV",unit="chunk"),start=1):
        chunk=tickers[k:k+chunk_size]
        key=_cache_key(chunk,start,end,auto_adjust,repair)
        p=cache_dir/f"yf_{key}.parquet"
        d=None
        loaded_cache=False
        if p.exists():
            try:
                d=pd.read_parquet(p)
                d=_normalize_download(d,chunk)
                loaded_cache=True; cache_hits+=1
            except Exception as exc:
                logger.warning("invalid yfinance cache %s: %s; redownloading",p.name,exc)
                d=None

        if d is None:
            last=None
            for attempt in range(retries):
                try:
                    d=yf.download(
                        chunk,start=start,end=end,interval="1d",group_by="column",
                        auto_adjust=auto_adjust,repair=repair,actions=False,
                        threads=threads,progress=False,keepna=True,timeout=30,
                        multi_level_index=True,
                    )
                    d=_normalize_download(d,chunk)
                    if d.empty: raise RuntimeError("empty yfinance response")
                    keep=[c for c in d.columns if str(c[0]) in FIELDS]
                    d=d.loc[:,keep].sort_index(axis=1)
                    last=None; break
                except Exception as exc:
                    last=exc
                    if attempt+1<retries:
                        logger.warning(
                            "yfinance chunk %d/%d failed (attempt %d/%d): %s; retrying",
                            chunk_no,len(starts),attempt+1,retries,exc,
                        )
                        time.sleep(pause*(2**attempt))
            if last is not None:
                # Do not abort yet: individual recovery may succeed even if a mass batch failed.
                logger.warning("mass yfinance chunk %d/%d failed after %d attempts; falling back to individual symbols",chunk_no,len(starts),retries)
                d=pd.DataFrame()

        missing=_missing_tickers(d,chunk)
        if missing:
            logger.warning(
                "yfinance chunk %d/%d has %d/%d empty symbols; starting individual recovery: %s",
                chunk_no,len(starts),len(missing),len(chunk),", ".join(missing),
            )
            for ticker in progress(missing,total=len(missing),desc=f"retry chunk {chunk_no}",unit="ticker",leave=False):
                recovered=None; source=""
                for attempt in range(1,individual_retries+1):
                    retry_attempts[ticker]=attempt
                    try:
                        recovered,source=_single_download(
                            ticker,start,end,auto_adjust=auto_adjust,repair=repair,timeout=45.0,
                        )
                        break
                    except Exception as exc:
                        if attempt<individual_retries:
                            wait=max(1.0,pause)*(2**(attempt-1))
                            logger.warning(
                                "retry %s attempt %d/%d failed: %s; sleeping %.1fs",
                                ticker,attempt,individual_retries,exc,wait,
                            )
                            time.sleep(wait)
                        else:
                            logger.error("UNRESOLVED Yahoo ticker %s after %d individual attempts: %s",ticker,individual_retries,exc)
                if recovered is not None:
                    # Enforce a common tz-naive *local trading-date* index before concat.
                    # Ticker.history may be Asia/Tokyo-aware while yf.download is naive.
                    d=_normalize_calendar_index(d)
                    recovered=_normalize_calendar_index(recovered)
                    # Replace any empty duplicate columns for this symbol with recovered data.
                    if isinstance(d.columns,pd.MultiIndex) and ticker in set(map(str,d.columns.get_level_values(1))):
                        d=d.loc[:,d.columns.get_level_values(1).astype(str)!=ticker]
                    d=pd.concat([d,recovered],axis=1)
                    d=d.loc[:,~d.columns.duplicated()].sort_index(axis=1)
                    recovered_sources[ticker]=source
                    logger.info("recovered Yahoo ticker %s via %s | rows=%d",ticker,source,int(_ticker_close(d,ticker).notna().sum()))

        # Cache the enriched batch. On future cache hits it is still validated again.
        if d is not None and not d.empty:
            d.to_parquet(p)
            pieces.append(d)
        if pause>0 and not loaded_cache:
            time.sleep(pause)

    if not pieces:
        raise RuntimeError("Yahoo/yfinance returned no usable OHLCV data")

    pieces=[_normalize_calendar_index(x) for x in pieces]
    out=pd.concat(pieces,axis=1)
    out=out.loc[:,~out.columns.duplicated()].sort_index().sort_index(axis=1)
    out=_normalize_calendar_index(out)

    unresolved=_missing_tickers(out,tickers)
    audit=[]
    for ticker in tickers:
        c=_ticker_close(out,ticker).dropna()
        audit.append({
            "ticker":ticker,
            "status":"UNRESOLVED" if ticker in unresolved else "OK",
            "recovery_source":recovered_sources.get(ticker,"batch_or_cache"),
            "individual_attempts":retry_attempts.get(ticker,0),
            "close_observations":int(len(c)),
            "first_date":str(c.index.min().date()) if len(c) else "",
            "last_date":str(c.index.max().date()) if len(c) else "",
        })
    audit_df=pd.DataFrame(audit)
    if audit_path is not None:
        ap=Path(audit_path); ap.parent.mkdir(parents=True,exist_ok=True)
        audit_df.to_csv(ap,index=False)

    logger.info(
        "yfinance complete | tickers=%d | chunks=%d | cache_hits=%d | recovered_individually=%d | unresolved=%d",
        len(tickers),len(starts),cache_hits,len(recovered_sources),len(unresolved),
    )
    if unresolved:
        logger.error("Yahoo unresolved symbols after recovery: %s",", ".join(unresolved))
        if strict_unresolved:
            raise RuntimeError(
                "locked-confirmatory download incomplete after individual recovery; "
                f"unresolved={len(unresolved)}: {', '.join(unresolved)}. "
                f"See {audit_path or 'download audit'}"
            )
    return out

def extract_field(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    if field not in panel.columns.get_level_values(0): raise KeyError(field)
    x=panel[field].copy()
    x=x.apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    return x


def select_balanced_assets(
    close: pd.DataFrame, volume: pd.DataFrame, calibration_start: str, calibration_end: str,
    min_coverage: float=0.985, max_assets: int=220, method: str="coverage",
) -> list[str]:
    """Select assets ex ante using only data through calibration_end.

    method='dollar_volume' is appropriate only when all tickers share a currency.
    Cross-currency markets should use 'coverage' unless FX conversion is explicitly added.
    """
    cal=close.loc[calibration_start:calibration_end]
    vol=volume.loc[calibration_start:calibration_end]
    coverage=cal.notna().mean()
    elig=coverage[coverage>=min_coverage].index
    if method=="dollar_volume":
        score=(cal*vol).replace([np.inf,-np.inf],np.nan).median().reindex(elig)
        order=score.sort_values(ascending=False).index
    elif method=="coverage":
        # Deterministic tie-break by ticker; no cross-currency liquidity comparison.
        tmp=pd.DataFrame({"coverage":coverage.reindex(elig),"ticker":elig.astype(str)},index=elig)
        order=tmp.sort_values(["coverage","ticker"],ascending=[False,True]).index
    else:
        raise ValueError("selection method must be 'coverage' or 'dollar_volume'")
    return order[:max_assets].tolist()
