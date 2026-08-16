from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import yfinance as yf

TICKER="SSM.AX"
FIELDS=("Open","High","Low","Close","Volume")

def sha256_file(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def norm_index(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return df
    x=df.copy()
    idx=pd.DatetimeIndex(pd.to_datetime(x.index))
    if idx.tz is not None: idx=idx.tz_localize(None)
    x.index=idx
    return x.loc[~x.index.duplicated(keep="last")].sort_index()

def plain_single(df: pd.DataFrame,ticker:str) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    x=df.copy()
    if isinstance(x.columns,pd.MultiIndex):
        l0=set(map(str,x.columns.get_level_values(0)))
        l1=set(map(str,x.columns.get_level_values(1)))
        if "Close" in l0:
            try: x=x.xs(ticker,axis=1,level=1,drop_level=True)
            except Exception: x.columns=x.columns.get_level_values(0)
        elif "Close" in l1:
            try: x=x.xs(ticker,axis=1,level=0,drop_level=True)
            except Exception: x.columns=x.columns.get_level_values(1)
        else: return pd.DataFrame()
    x.columns=[str(c) for c in x.columns]
    return norm_index(x)

def to_panel(x:pd.DataFrame,ticker:str)->pd.DataFrame:
    if any(c not in x.columns for c in FIELDS):
        raise RuntimeError(f"{ticker}: missing required OHLCV columns, have={list(x.columns)}")
    y=x[list(FIELDS)].copy()
    for c in FIELDS: y[c]=pd.to_numeric(y[c],errors="coerce")
    y=y.replace([np.inf,-np.inf],np.nan)
    y.columns=pd.MultiIndex.from_product([FIELDS,[ticker]],names=["Price","Ticker"])
    return norm_index(y)

def close_n(panel:pd.DataFrame,ticker:str)->int:
    if panel is None or panel.empty or not isinstance(panel.columns,pd.MultiIndex): return 0
    key=("Close",ticker)
    if key not in panel.columns: return 0
    return int(pd.to_numeric(panel[key],errors="coerce").notna().sum())

def fetch_rescue(ticker,start,end):
    attempts=[]
    paths=[
      ("yf.download(auto_adjust=True,repair=False)",
       lambda: yf.download(ticker,start=start,end=end,interval="1d",auto_adjust=True,repair=False,
                           actions=False,threads=False,progress=False,keepna=True,timeout=45,
                           multi_level_index=False)),
      ("Ticker.history(auto_adjust=True,repair=False)",
       lambda: yf.Ticker(ticker).history(start=start,end=end,interval="1d",auto_adjust=True,repair=False,
                                         actions=False,keepna=True,timeout=45,raise_errors=True)),
    ]
    for name,getter in paths:
        try:
            x=plain_single(getter(),ticker)
            n=int(pd.to_numeric(x.get("Close"),errors="coerce").notna().sum()) if "Close" in x else 0
            if n>0:
                attempts.append({"path":name,"status":"PASS","rows":n,
                                 "first":str(x.dropna(subset=["Close"]).index.min().date()),
                                 "last":str(x.dropna(subset=["Close"]).index.max().date())})
                return to_panel(x,ticker),name,attempts
            attempts.append({"path":name,"status":"EMPTY"})
        except Exception as exc:
            attempts.append({"path":name,"status":"ERROR","error":f"{type(exc).__name__}: {exc}"})

    # Raw fallback, converted to the same auto-adjusted OHLC convention.
    rawpaths=[
      ("yf.download(raw repair=False)+AdjCloseFactor",
       lambda: yf.download(ticker,start=start,end=end,interval="1d",auto_adjust=False,repair=False,
                           actions=False,threads=False,progress=False,keepna=True,timeout=45,
                           multi_level_index=False)),
      ("Ticker.history(raw repair=False)+AdjCloseFactor",
       lambda: yf.Ticker(ticker).history(start=start,end=end,interval="1d",auto_adjust=False,repair=False,
                                         actions=False,keepna=True,timeout=45,raise_errors=True)),
    ]
    for name,getter in rawpaths:
        try:
            x=plain_single(getter(),ticker)
            if x.empty or "Adj Close" not in x or "Close" not in x:
                attempts.append({"path":name,"status":"NO_USABLE_ADJ_CLOSE"}); continue
            close=pd.to_numeric(x["Close"],errors="coerce")
            adj=pd.to_numeric(x["Adj Close"],errors="coerce")
            factor=(adj/close).replace([np.inf,-np.inf],np.nan)
            y=x.copy()
            for c in ("Open","High","Low","Close"):
                y[c]=pd.to_numeric(y[c],errors="coerce")*factor
            y["Volume"]=pd.to_numeric(y["Volume"],errors="coerce")
            n=int(y["Close"].notna().sum())
            if n>0:
                attempts.append({"path":name,"status":"PASS","rows":n,
                                 "first":str(y.dropna(subset=["Close"]).index.min().date()),
                                 "last":str(y.dropna(subset=["Close"]).index.max().date())})
                return to_panel(y,ticker),name,attempts
            attempts.append({"path":name,"status":"EMPTY_AFTER_ADJUST"})
        except Exception as exc:
            attempts.append({"path":name,"status":"ERROR","error":f"{type(exc).__name__}: {exc}"})
    raise RuntimeError("All SSM.AX repair=False rescue paths failed:\n"+json.dumps(attempts,indent=2))

def locate_chunk(cache_dir:Path,ticker:str):
    hits=[]
    for p in sorted(cache_dir.glob("yf_*.parquet")):
        try: d=pd.read_parquet(p)
        except Exception: continue
        if not isinstance(d.columns,pd.MultiIndex): continue
        l0=set(map(str,d.columns.get_level_values(0)))
        l1=set(map(str,d.columns.get_level_values(1)))
        if "Close" in l1 and "Close" not in l0:
            d=d.swaplevel(0,1,axis=1).sort_index(axis=1)
            l1=set(map(str,d.columns.get_level_values(1)))
        if ticker in l1: hits.append((p,norm_index(d)))
    if len(hits)!=1:
        raise RuntimeError(f"Expected exactly one cached chunk containing {ticker}; found {len(hits)}: {[str(x[0]) for x in hits]}")
    return hits[0]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config/research_h7_refractory.yaml")
    ap.add_argument("--run-dir",default="runs/h7_refractory_markets/australia")
    a=ap.parse_args()
    cfgp=Path(a.config); run=Path(a.run_dir); cache=run/"cache"; da=run/"download_audit.csv"
    if not da.exists(): raise FileNotFoundError(da)
    aud=pd.read_csv(da)
    unresolved=aud.loc[aud["status"].astype(str).str.upper().eq("UNRESOLVED"),"ticker"].astype(str).tolist()
    if unresolved!=[TICKER]:
        raise RuntimeError(f"Refusing targeted rescue: expected only {TICKER} unresolved, got {unresolved}")
    cfg=yaml.safe_load(cfgp.read_text(encoding="utf-8-sig")); g=cfg["global"]
    start=str(g["download_start"]); e=g.get("download_end"); end=None if e in (None,"","null") else str(e)
    cachep,d=locate_chunk(cache,TICKER)
    old_sha=sha256_file(cachep); old_n=close_n(d,TICKER)
    if old_n!=0: raise RuntimeError(f"{TICKER} already has {old_n} cached Close rows; refusing overwrite")
    rescued,source,attempts=fetch_rescue(TICKER,start,end); n=close_n(rescued,TICKER)
    mask=d.columns.get_level_values(1).astype(str)!=TICKER
    merged=pd.concat([norm_index(d.loc[:,mask]),norm_index(rescued)],axis=1)
    merged=norm_index(merged); merged=merged.loc[:,~merged.columns.duplicated()].sort_index(axis=1)
    if close_n(merged,TICKER)!=n: raise RuntimeError("Post-merge verification failed")
    merged.to_parquet(cachep)
    new_sha=sha256_file(cachep)
    audit={
      "timestamp_utc":datetime.now(timezone.utc).isoformat(),
      "purpose":"technical_data_acquisition_rescue_only",
      "market":"AUSTRALIA","ticker":TICKER,
      "scientific_design_changed":False,"source_code_changed":False,"config_changed":False,
      "universe_changed":False,"event_or_pair_definition_changed":False,"inference_observed":False,
      "reason":"Standard repair=True yfinance path failed for the sole unresolved frozen symbol; rescue uses repair=False with no price imputation.",
      "download_start":start,"download_end":end,"rescue_source":source,"rescue_close_rows":n,
      "rescue_first_date":str(rescued.index.min().date()),"rescue_last_date":str(rescued.index.max().date()),
      "attempts":attempts,"cache_file":str(cachep),
      "cache_sha256_before":old_sha,"cache_sha256_after":new_sha,"old_usable_close_rows":old_n
    }
    apath=run/"SSM_AX_technical_data_rescue.json"
    apath.write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps({"status":"SSM_AX_TECHNICAL_RESCUE_OK","source":source,"close_rows":n,
                      "cache_file":str(cachep),"audit":str(apath),
                      "next":"Rerun the exact same vpsh run command for AUSTRALIA."},indent=2))

if __name__=="__main__": main()
