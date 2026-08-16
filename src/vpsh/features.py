from __future__ import annotations
import numpy as np
import pandas as pd
from . import native
from .data import extract_field


def range_log_vol(panel: pd.DataFrame, tickers: list[str], prefer_cuda: bool=True, eps: float=1e-8) -> pd.DataFrame:
    O=extract_field(panel,"Open").reindex(columns=tickers)
    H=extract_field(panel,"High").reindex(columns=tickers)
    L=extract_field(panel,"Low").reindex(columns=tickers)
    C=extract_field(panel,"Close").reindex(columns=tickers)
    rs=native.rogers_satchell(O.to_numpy(np.float32),H.to_numpy(np.float32),L.to_numpy(np.float32),C.to_numpy(np.float32),prefer_cuda)
    # Log-vol makes the linear residualization/operator much less dominated by a few crisis days.
    lv=np.log(np.maximum(rs,eps)).astype(np.float32)
    lv[~np.isfinite(rs)]=np.nan
    return pd.DataFrame(lv,index=O.index,columns=tickers)


def build_market_residual_panel(
    asset_logvol: pd.DataFrame,
    market_logvol: pd.Series,
    residual_window: int=504,
    residual_min_obs: int=378,
    z_window: int=504,
    z_min_obs: int=378,
    clip: float=8.0,
) -> tuple[pd.DataFrame,pd.DataFrame]:
    idx=asset_logvol.index.intersection(market_logvol.index)
    V=asset_logvol.reindex(idx).to_numpy(np.float32)
    m=market_logvol.reindex(idx).to_numpy(np.float32)
    X=native.rolling_market_residuals(V,m,residual_window,residual_min_obs)
    Z=native.rolling_standardize(X,z_window,z_min_obs,clip=clip)
    x=pd.DataFrame(X,index=idx,columns=asset_logvol.columns)
    z=pd.DataFrame(Z,index=idx,columns=asset_logvol.columns)
    return x,z


def market_stress(
    market_logvol: pd.Series,
    lookback: int=504,
    min_obs: int=378,
    threshold_lookback: int=1260,
    threshold_min_obs: int=756,
    q: float=0.99,
) -> pd.DataFrame:
    v=market_logvol.astype(float)
    # All conditioning is strictly one-sided: today's stress uses only t-1 and earlier moments.
    mu=v.rolling(lookback,min_periods=min_obs).mean().shift(1)
    sd=v.rolling(lookback,min_periods=min_obs).std(ddof=1).shift(1)
    S=(v-mu)/(sd+1e-12)
    threshold=S.rolling(threshold_lookback,min_periods=threshold_min_obs).quantile(q).shift(1)
    normal=S.rolling(threshold_lookback,min_periods=threshold_min_obs).quantile(0.75).shift(1)
    return pd.DataFrame({"market_logvol":v,"stress":S,"event_threshold":threshold,"normal_threshold":normal})


def close_returns(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    C=extract_field(panel,"Close").reindex(columns=tickers)
    return np.log(C).diff().replace([np.inf,-np.inf],np.nan)


def current_dependency_features(returns: pd.DataFrame, window: int=21, min_obs: int=15) -> pd.DataFrame:
    """Trailing average pair-correlation and leading-correlation-eigenvalue share.

    Computed on small T x N blocks via their Gram matrix, avoiding an N x N eigendecomposition.
    """
    R=returns.to_numpy(float); T,N=R.shape
    avg=np.full(T,np.nan); lead=np.full(T,np.nan)
    for t in range(T):
        lo=max(0,t-window+1); block=R[lo:t+1]
        good=np.isfinite(block).mean(axis=0)>=0.95
        B=block[:,good]
        if B.shape[0]<min_obs or B.shape[1]<3: continue
        # Drop rows with any remaining missing among retained names.
        B=B[np.isfinite(B).all(axis=1)]
        if B.shape[0]<min_obs: continue
        B=B-B.mean(axis=0,keepdims=True)
        sd=B.std(axis=0,ddof=1); keep=sd>1e-12; B=B[:,keep]; sd=sd[keep]
        if B.shape[1]<3: continue
        Z=B/sd
        # Mean pair correlation from squared cross-sectional sum identity.
        row_sums=Z.sum(axis=1)
        sum_off=(np.sum(row_sums**2)-np.sum(Z**2))/(B.shape[0]-1)
        n=B.shape[1]
        avg[t]=sum_off/(n*(n-1))
        G=(Z@Z.T)/(B.shape[0]-1)
        ev=np.linalg.eigvalsh(G)
        lead[t]=ev[-1]/max(ev.sum(),1e-12)
    return pd.DataFrame({"avg_corr":avg,"lambda1_share":lead},index=returns.index)


def neutral_fill_short_gaps(z: pd.DataFrame, max_gap: int=3) -> tuple[pd.DataFrame,dict]:
    """Fill only short internal NaN gaps with the standardized conditional mean (0).

    This is intended for exchange-specific holidays/data holes after residualization and z-scoring.
    Long gaps (IPOs, delistings, broken histories) remain NaN and therefore cannot silently enter fits.
    """
    out=z.copy(); filled=0; total=int(out.isna().sum().sum())
    for c in out.columns:
        a=out[c].to_numpy(copy=True); bad=~np.isfinite(a); i=0
        while i<len(a):
            if not bad[i]: i+=1; continue
            j=i+1
            while j<len(a) and bad[j]: j+=1
            if i>0 and j<len(a) and (j-i)<=max_gap and np.isfinite(a[i-1]) and np.isfinite(a[j]):
                a[i:j]=0.0; filled+=j-i
            i=j
        out[c]=a
    return out,{"filled_short_gap_cells":int(filled),"initial_nan_cells":total,"fill_fraction_of_all_cells":float(filled/out.size)}
