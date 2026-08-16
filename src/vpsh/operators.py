from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .native import ridge_operator
from .runtime import get_logger, progress, selected_backend


@dataclass
class GeometryFit:
    B: np.ndarray
    operators: list[np.ndarray]
    g: np.ndarray
    factorization_fraction: float
    loo_factorization_fraction: float
    rows_used: list[int]


def _complete_pairs(Z: np.ndarray, start: int, end: int, h: int) -> tuple[np.ndarray,np.ndarray]:
    """Pairs X_s -> X_{s+h} fully contained in [start,end)."""
    if end-start <= h+2: return np.empty((0,Z.shape[1]),np.float32),np.empty((0,Z.shape[1]),np.float32)
    X=Z[start:end-h]
    Y=Z[start+h:end]
    good=np.isfinite(X).all(axis=1)&np.isfinite(Y).all(axis=1)
    X=X[good].astype(np.float32,copy=False); Y=Y[good].astype(np.float32,copy=False)
    if X.size:
        # Window centering removes a residual intercept without contaminating coefficient geometry.
        X=X-X.mean(axis=0,keepdims=True); Y=Y-Y.mean(axis=0,keepdims=True)
    return np.ascontiguousarray(X),np.ascontiguousarray(Y)


def factorize_horizons(ops: list[np.ndarray], zero_diagonal: bool=True) -> tuple[np.ndarray,np.ndarray,float]:
    if not ops: raise ValueError("no operators")
    A=np.stack(ops).astype(np.float32,copy=True)
    if zero_diagonal:
        ii=np.arange(A.shape[1]); A[:,ii,ii]=0.0
    M=A.reshape(A.shape[0],-1).astype(np.float64)
    G=M@M.T
    vals,vecs=np.linalg.eigh(G)
    k=int(np.argmax(vals)); lam=max(float(vals[k]),0.0)
    u=vecs[:,k]
    sigma=np.sqrt(max(lam,1e-30))
    B=(u[:,None,None]*A).sum(axis=0)/sigma
    norm=float(np.linalg.norm(B))
    if norm<=1e-12: raise ValueError("degenerate geometry")
    B=(B/norm).astype(np.float32)
    g=np.array([float(np.vdot(a,B)) for a in A],dtype=float)
    # Fix SVD sign ambiguity by making total horizon loading positive.
    if np.nansum(g)<0:
        B=-B; g=-g
    frac=lam/max(float(np.trace(G)),1e-30)
    return B,g,frac




def leave_one_horizon_out_fraction(ops: list[np.ndarray]) -> float:
    """Energy-weighted reconstruction fraction for a held-out horizon.

    For each h, estimate the common geometry from all other horizons, then optimally project
    the held-out A_h onto that one-dimensional geometry. No held-out edge information is used
    to choose B, only the scalar loading g_h is fitted.
    """
    if len(ops)<3: return np.nan
    scores=[]; weights=[]
    for k,Ahold in enumerate(ops):
        train=[A for i,A in enumerate(ops) if i!=k]
        B,_,_=factorize_horizons(train,zero_diagonal=True)
        Ah=np.asarray(Ahold,dtype=np.float64).copy(); np.fill_diagonal(Ah,0.0)
        g=float(np.vdot(Ah,B)); den=float(np.sum(Ah*Ah))
        if den<=1e-30: continue
        resid=float(np.sum((Ah-g*B)**2))
        scores.append(max(-1.0,1.0-resid/den)); weights.append(den)
    if not scores: return np.nan
    return float(np.average(scores,weights=weights))

def fit_geometry_block(
    Z: np.ndarray,
    start: int,
    end: int,
    horizons: list[int],
    ridge_alpha: dict[int,float] | float,
    min_rows: int=40,
    prefer_cuda: bool=True,
) -> GeometryFit:
    ops=[]; rows=[]
    for h in horizons:
        X,Y=_complete_pairs(Z,start,end,h)
        if len(X)<min_rows: raise ValueError(f"too few complete rows for h={h}: {len(X)}")
        alpha=float(ridge_alpha[h] if isinstance(ridge_alpha,dict) else ridge_alpha)
        lam=alpha*len(X)  # dimensionless penalty because Z is standardized
        A=ridge_operator(X,Y,lam,prefer_cuda=prefer_cuda)
        ops.append(A); rows.append(len(X))
    B,g,frac=factorize_horizons(ops,zero_diagonal=True)
    loo=leave_one_horizon_out_fraction(ops)
    return GeometryFit(B=B,operators=ops,g=g,factorization_fraction=frac,loo_factorization_fraction=loo,rows_used=rows)


def select_ridge_alphas(
    z: pd.DataFrame,
    horizons: list[int],
    calibration_start: str,
    calibration_end: str,
    operator_window: int,
    validation_size: int,
    alpha_grid: list[float],
    n_anchors: int=5,
    min_rows: int=80,
    prefer_cuda: bool=True,
) -> tuple[dict[int,float],pd.DataFrame]:
    """Blocked forward validation inside the calibration period; chosen alpha is then frozen."""
    Z=z.to_numpy(np.float32); idx=z.index
    lo=int(idx.searchsorted(pd.Timestamp(calibration_start),side="left"))
    hi=int(idx.searchsorted(pd.Timestamp(calibration_end),side="right"))
    first=lo+operator_window+max(horizons)
    last=hi-validation_size-max(horizons)-1
    if last<=first: raise ValueError("calibration interval is too short for ridge selection")
    anchors=np.unique(np.linspace(first,last,n_anchors,dtype=int))
    records=[]; chosen={}
    total=len(horizons)*len(anchors)*len(alpha_grid)
    backend=selected_backend(prefer_cuda)["selected_compute_backend"]
    logger=get_logger()
    with progress(total=total,desc=f"ridge CV [{backend}]",unit="fit",leave=True) as bar:
        for h in horizons:
            scores={float(a):[] for a in alpha_grid}
            for anchor in anchors:
                tr_start=anchor-operator_window-h
                tr_end=anchor
                Xtr,Ytr=_complete_pairs(Z,tr_start,tr_end,h)
                Xv,Yv=_complete_pairs(Z,anchor, min(anchor+validation_size+h,hi), h)
                if len(Xtr)<min_rows or len(Xv)<max(10,h):
                    bar.update(len(alpha_grid)); continue
                for alpha in alpha_grid:
                    A=ridge_operator(Xtr,Ytr,float(alpha)*len(Xtr),prefer_cuda=prefer_cuda)
                    pred=Xv@A.T
                    mse=float(np.mean((Yv-pred)**2))
                    scores[float(alpha)].append(mse)
                    records.append({"horizon":h,"anchor":str(idx[anchor].date()),"alpha":float(alpha),"mse":mse,"n_train":len(Xtr),"n_valid":len(Xv)})
                    bar.update(1)
            mean={a:(np.mean(v) if v else np.inf) for a,v in scores.items()}
            chosen[h]=float(min(mean,key=mean.get))
            logger.info("ridge CV h=%s selected alpha=%g via %s",h,chosen[h],backend)
    return chosen,pd.DataFrame(records)


def operator_rank_stats(B: np.ndarray) -> dict:
    s=np.linalg.svd(np.asarray(B,float),compute_uv=False)
    s=np.maximum(s,0.0); total=s.sum()
    p=s/total if total>0 else np.zeros_like(s)
    nz=p[p>0]
    effective=float(np.exp(-np.sum(nz*np.log(nz)))) if len(nz) else np.nan
    stable=float(np.sum(s*s)/max(float(s[0]*s[0]),1e-30)) if len(s) else np.nan
    energy=np.cumsum(s*s)/max(float(np.sum(s*s)),1e-30)
    r90=int(np.searchsorted(energy,0.90)+1)
    r95=int(np.searchsorted(energy,0.95)+1)
    return {"effective_rank":effective,"stable_rank":stable,"rank90":r90,"rank95":r95,"top_singular":float(s[0])}


def estimate_rolling_geometry(
    z: pd.DataFrame,
    horizons: list[int],
    ridge_alpha: dict[int,float],
    window: int,
    step: int,
    out_dir: str | Path,
    start: str | None=None,
    end: str | None=None,
    min_rows: int=80,
    prefer_cuda: bool=True,
) -> tuple[pd.DataFrame,Path]:
    """Causal rolling geometry for visualization/secondary analyses, NOT primary hysteresis timing.

    A rolling window is admissible only when every requested horizon has at least ``min_rows``
    fully observed X_s -> X_{s+h} pairs across the frozen asset universe.  Early windows can be
    inadmissible because residualization/z-scoring require a long causal warm-up, or because a
    calibration-selected stock does not yet have enough history.  Such windows are skipped rather
    than imputed: long IPO/delisting/data gaps therefore never become artificial zero-volatility
    observations and never contaminate the propagation operator.
    """
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    Z=z.to_numpy(np.float32); idx=z.index; N=Z.shape[1]
    lo=window+max(horizons)
    if start is not None: lo=max(lo,int(idx.searchsorted(pd.Timestamp(start),side="left")))
    hi=len(idx) if end is None else int(idx.searchsorted(pd.Timestamp(end),side="right"))
    anchors=list(range(lo,hi,step))
    if not anchors:
        raise ValueError("no rolling anchors fall inside the requested interval")

    mmap_path=out_dir/"rolling_B.npy"
    work_path=out_dir/"rolling_B_work.npy"
    # Allocate for the maximum possible number of windows.  Valid windows are packed from zero;
    # the temporary file is compacted to the exact final shape after estimation.
    mm=np.lib.format.open_memmap(work_path,mode="w+",dtype=np.float32,shape=(len(anchors),N,N))
    rec=[]; skipped=[]; prev=None; valid_k=0
    backend=selected_backend(prefer_cuda)["selected_compute_backend"]
    logger=get_logger()

    for a in progress(anchors,total=len(anchors),desc=f"rolling operators [{backend}]",unit="window"):
        try:
            fit=fit_geometry_block(Z,a-window,a,horizons,ridge_alpha,min_rows=min_rows,prefer_cuda=prefer_cuda)
        except ValueError as exc:
            skipped.append({
                "position":int(a),
                "date":pd.Timestamp(idx[a]),
                "window_start":pd.Timestamp(idx[max(0,a-window)]),
                "reason":str(exc),
            })
            continue

        B=fit.B
        if prev is not None and float(np.vdot(B,prev))<0:
            B=-B; fit.g=-fit.g
        mm[valid_k]=B; prev=B.copy()
        row={
            "k":valid_k,
            "position":a,
            "date":idx[a],
            "factorization_fraction":fit.factorization_fraction,
            "loo_factorization_fraction":fit.loo_factorization_fraction,
            "min_complete_rows":int(min(fit.rows_used)),
        }
        row.update({f"g_h{h}":float(g) for h,g in zip(horizons,fit.g)})
        rec.append(row)
        valid_k+=1

    mm.flush(); del mm

    skipdf=pd.DataFrame(skipped)
    if len(skipdf):
        skipdf.to_csv(out_dir/"rolling_skipped_windows.csv",index=False)

    if valid_k==0:
        try: work_path.unlink()
        except FileNotFoundError: pass
        first_reason=skipped[0]["reason"] if skipped else "unknown"
        raise ValueError(
            "no admissible rolling-operator windows: all anchors had fewer than "
            f"min_rows={min_rows} complete pairs for at least one horizon; first failure: {first_reason}"
        )

    # Compact the temporary memmap so rolling_B.npy has exactly one matrix per row in rg.
    src=np.load(work_path,mmap_mode="r")
    final=np.lib.format.open_memmap(mmap_path,mode="w+",dtype=np.float32,shape=(valid_k,N,N))
    chunk=64
    for i in range(0,valid_k,chunk):
        final[i:min(i+chunk,valid_k)]=src[i:min(i+chunk,valid_k)]
    final.flush(); del final; del src
    try: work_path.unlink()
    except FileNotFoundError: pass

    df=pd.DataFrame(rec)
    meta={
        "shape":[valid_k,N,N],"dtype":"float32","horizons":horizons,
        "window":window,"step":step,"tickers":list(z.columns),
        "requested_windows":len(anchors),"valid_windows":valid_k,
        "skipped_windows":len(skipped),"min_rows":int(min_rows),
        "first_valid_date":str(pd.Timestamp(df.date.iloc[0]).date()),
        "last_valid_date":str(pd.Timestamp(df.date.iloc[-1]).date()),
    }
    (out_dir/"rolling_B_meta.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    df.to_parquet(out_dir/"rolling_geometry.parquet",index=False)

    if skipped:
        logger.warning(
            "rolling operators | skipped=%d/%d inadmissible windows (no imputation) | first_valid=%s | backend=%s",
            len(skipped),len(anchors),meta["first_valid_date"],backend,
        )
    logger.info(
        "rolling operators complete | valid=%d | skipped=%d | first_valid=%s | last_valid=%s | backend=%s",
        valid_k,len(skipped),meta["first_valid_date"],meta["last_valid_date"],backend,
    )
    return df,mmap_path


def fit_horizon_decay(g_by_window: pd.DataFrame, horizons: list[int]) -> dict:
    cols=[f"g_h{h}" for h in horizons]
    g=np.nanmedian(np.abs(g_by_window[cols].to_numpy(float)),axis=0)
    mask=np.isfinite(g)&(g>1e-12)
    h=np.asarray(horizons,float)[mask]; y=np.log(g[mask])
    if len(h)<3: return {}
    # Exponential: log g = a - h/tau
    X=np.c_[np.ones(len(h)),h]; be=np.linalg.lstsq(X,y,rcond=None)[0]; pe=X@be
    # Power: log g = a - alpha log h
    Xp=np.c_[np.ones(len(h)),np.log(h)]; bp=np.linalg.lstsq(Xp,y,rcond=None)[0]; pp=Xp@bp
    sst=float(np.sum((y-y.mean())**2))
    r2e=1-float(np.sum((y-pe)**2))/max(sst,1e-30); r2p=1-float(np.sum((y-pp)**2))/max(sst,1e-30)
    return {
        "median_abs_g":{str(int(k)):float(v) for k,v in zip(np.asarray(horizons)[mask],g[mask])},
        "exponential":{"tau":float(-1/be[1]) if be[1]<0 else np.inf,"r2":r2e},
        "power":{"alpha":float(-bp[1]),"r2":r2p},
    }
