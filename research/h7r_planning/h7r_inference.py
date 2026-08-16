from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import optimize, stats


def safe_z(x):
    x=np.asarray(x,float)
    sd=float(np.std(x,ddof=1)) if len(x)>1 else 0.0
    return np.zeros_like(x) if not np.isfinite(sd) or sd<=1e-12 else (x-float(np.mean(x)))/sd


def prepare_h7r(df: pd.DataFrame) -> pd.DataFrame:
    age="log1p_sessions_recovery_confirm_to_next_peak"
    need=["market","C_recovery","D_shock_next","deltaS_next",age,"next_peak_date"]
    d=df.dropna(subset=need).copy()
    out=[]
    for m,g in d.groupby("market",sort=True):
        g=g.sort_values("next_peak_date").copy()
        g["C_z"]=safe_z(g.C_recovery)
        g["D_z"]=safe_z(g.D_shock_next)
        g["deltaS_z"]=safe_z(g.deltaS_next)
        g["logage_confirm_z"]=safe_z(g[age])
        out.append(g)
    return pd.concat(out,ignore_index=True)


def _reml(q, groups):
    sigma2=float(np.exp(2*q[0]))
    tau2=float(np.exp(2*q[1]))
    p=4
    A=np.zeros((p,p)); b=np.zeros(p); n=0; store=[]; ldv=0.0
    try:
        for g in groups:
            X=np.column_stack([np.ones(len(g)),g.C_z,g.deltaS_z,g.logage_confirm_z])
            y=g.D_z.to_numpy(float)
            z=g.C_z.to_numpy(float)[:,None]
            V=tau2*(z@z.T)+sigma2*np.eye(len(g))
            sign,ld=np.linalg.slogdet(V)
            if sign<=0: return 1e100,None
            Vi=np.linalg.solve(V,np.eye(len(g)))
            A+=X.T@Vi@X; b+=X.T@Vi@y; ldv+=ld; n+=len(g)
            store.append((X,y,Vi))
        beta=np.linalg.pinv(A)@b
        rss=sum(float((y-X@beta).T@Vi@(y-X@beta)) for X,y,Vi in store)
        sa,lda=np.linalg.slogdet(A)
        if sa<=0: return 1e100,None
        nll=.5*(ldv+lda+rss+(n-p)*math.log(2*math.pi))
        return float(nll),(beta,sigma2,tau2)
    except Exception:
        return 1e100,None


def fit(df: pd.DataFrame) -> dict:
    d=prepare_h7r(df)
    groups=[g for _,g in d.groupby("market",sort=True)]
    starts=[[-.2,-1],[-.5,-.5],[0,-1.5],[-.2,-.2]]
    bounds=[(-6,3),(-6,2)]
    best=None
    for s in starts:
        r=optimize.minimize(lambda q:_reml(q,groups)[0],s,method="L-BFGS-B",bounds=bounds,
                            options={"maxiter":5000,"ftol":1e-13,"gtol":1e-9})
        if best is None or r.fun<best.fun: best=r
    nll,obj=_reml(best.x,groups)
    beta,sigma2,tau2=obj
    theta=float(beta[1])
    markets=sorted(d.market.unique())
    loo=[]
    for m in markets:
        dm=d[d.market!=m]
        gs=[g for _,g in dm.groupby("market",sort=True)]
        rb=None
        for s in starts:
            r=optimize.minimize(lambda q:_reml(q,gs)[0],s,method="L-BFGS-B",bounds=bounds)
            if rb is None or r.fun<rb.fun: rb=r
        _,o=_reml(rb.x,gs)
        loo.append(float(o[0][1]))
    v=np.asarray(loo)
    M=len(markets)
    se=float(np.sqrt((M-1)/M*np.sum((v-v.mean())**2)))
    tval=theta/se
    p=float(stats.t.cdf(tval,M-1))
    return {
        "estimate":theta,
        "market_jackknife_se":se,
        "t_market_jackknife":tval,
        "df":M-1,
        "p_less":p,
        "n_pairs":int(len(d)),
        "n_markets":M,
        "random_slope_sd":float(np.sqrt(tau2)),
        "residual_sd":float(np.sqrt(sigma2)),
        "loo":loo,
        "optimizer_success":bool(best.success),
    }
