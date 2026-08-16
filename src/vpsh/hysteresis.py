from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .operators import fit_geometry_block, GeometryFit
from .runtime import progress, selected_backend


@dataclass
class Event:
    event_id: str
    peak_pos: int
    peak_date: pd.Timestamp
    peak_stress: float


def detect_events(stress_df: pd.DataFrame, refractory: int=63, min_pre: int=504, min_post: int=252) -> list[Event]:
    S=stress_df["stress"].to_numpy(float); Q=stress_df["event_threshold"].to_numpy(float); idx=stress_df.index
    cand=np.flatnonzero(np.isfinite(S)&np.isfinite(Q)&(S>Q))
    if not len(cand): return []
    groups=[]; cur=[int(cand[0])]
    for p in cand[1:]:
        if int(p)-cur[-1] <= refractory: cur.append(int(p))
        else: groups.append(cur); cur=[int(p)]
    groups.append(cur)
    out=[]
    for g in groups:
        # Peak of the exceedance cluster, not the first threshold crossing.
        p=max(g,key=lambda k:S[k])
        if p<min_pre or p+min_post>=len(idx): continue
        out.append(Event(f"E{len(out)+1:02d}_{idx[p].date()}",p,idx[p],float(S[p])))
    return out


def _normalize_mean(mats: list[np.ndarray]) -> np.ndarray:
    if not mats: raise ValueError("no baseline matrices")
    ref=mats[0].astype(np.float64)
    acc=np.zeros_like(ref)
    for B in mats:
        X=B.astype(np.float64)
        if np.vdot(X,ref)<0: X=-X
        acc+=X
    n=np.linalg.norm(acc)
    if n<=1e-12: raise ValueError("degenerate baseline geometry")
    return (acc/n).astype(np.float32)


def _align(B: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return -B if float(np.vdot(B,ref))<0 else B


def matched_hysteresis_area(pre_S,pre_D,post_S,post_D,grid_size: int=128, bins: int=24) -> tuple[float,float,float]:
    """Matched-branch loop area using stress bins, robust to non-monotone/noisy paths.

    Positive area means the recovery branch has larger structural deformation than the
    ascent branch at the same contemporaneous stress level.
    """
    pre=pd.DataFrame({"S":np.asarray(pre_S,float),"D":np.asarray(pre_D,float)}).replace([np.inf,-np.inf],np.nan).dropna()
    post=pd.DataFrame({"S":np.asarray(post_S,float),"D":np.asarray(post_D,float)}).replace([np.inf,-np.inf],np.nan).dropna()
    if len(pre)<3 or len(post)<3: return np.nan,np.nan,np.nan
    lo=max(float(pre.S.min()),float(post.S.min())); hi=min(float(pre.S.max()),float(post.S.max()))
    if not np.isfinite(lo+hi) or hi<=lo: return np.nan,np.nan,np.nan
    edges=np.linspace(lo,hi,bins+1); centers=0.5*(edges[:-1]+edges[1:])
    def binned(df):
        k=np.digitize(df.S.to_numpy(float),edges)-1
        vals=np.full(bins,np.nan)
        for j in range(bins):
            x=df.D.to_numpy(float)[k==j]
            if len(x): vals[j]=float(np.mean(x))
        good=np.isfinite(vals)
        if good.sum()<2: return None
        return np.interp(centers,centers[good],vals[good])
    a=binned(pre); b=binned(post)
    if a is None or b is None: return np.nan,np.nan,np.nan
    grid=np.linspace(lo,hi,grid_size)
    ai=np.interp(grid,centers,a); bi=np.interp(grid,centers,b)
    area=float(np.trapezoid(bi-ai,grid)); span=float(hi-lo)
    return area,area/span,span

def _first_sustained_below(x: np.ndarray, threshold: float, start: int, consecutive: int) -> int | None:
    run=0
    for i in range(start,len(x)):
        if np.isfinite(x[i]) and x[i]<=threshold: run+=1
        else: run=0
        if run>=consecutive: return i-consecutive+1
    return None


def _daily_vol_half_life(stress: pd.Series, peak_pos: int, baseline: float, consecutive: int=5, max_post: int=504) -> float:
    s=stress.to_numpy(float); peak=s[peak_pos]
    if not np.isfinite(peak) or not np.isfinite(baseline) or peak<=baseline: return np.nan
    threshold=baseline+0.5*(peak-baseline)
    end=min(len(s),peak_pos+max_post+1)
    rel=_first_sustained_below(s[peak_pos:end],threshold,1,consecutive)
    return float(rel) if rel is not None else np.nan


def analyze_event_blocks(
    z: pd.DataFrame,
    stress_df: pd.DataFrame,
    event: Event,
    horizons: list[int],
    ridge_alpha: dict[int,float],
    block_size: int=63,
    n_pre: int=4,
    n_post: int=6,
    baseline_blocks: int=2,
    min_rows: int=35,
    prefer_cuda: bool=True,
) -> tuple[pd.DataFrame,dict]:
    """Primary H3/H4 estimator: event-relative, mutually non-overlapping blocks.

    The shock block is centered on the detected stress peak. No shock observation can remain
    mechanically inside a later recovery block.
    """
    idx=z.index; Z=z.to_numpy(np.float32)
    # stress_df and z must share the same index in pipeline; resolve peak by date to be safe.
    peak=int(idx.get_indexer([event.peak_date],method="nearest")[0])
    shock_start=peak-block_size//2; shock_end=shock_start+block_size
    specs=[]
    for k in range(n_pre,0,-1):
        end=shock_start-(k-1)*block_size; start=end-block_size
        specs.append((f"pre{-k}",start,end,"pre"))
    specs.append(("shock",shock_start,shock_end,"shock"))
    for k in range(1,n_post+1):
        start=shock_end+(k-1)*block_size; end=start+block_size
        specs.append((f"post{k}",start,end,"post"))
    if min(s for _,s,_,_ in specs)<0 or max(e for _,_,e,_ in specs)>len(idx):
        raise ValueError("event lacks enough data for requested non-overlapping blocks")

    fits=[]
    backend=selected_backend(prefer_cuda)["selected_compute_backend"]
    for label,s,e,phase in progress(specs,total=len(specs),desc=f"{event.event_id} blocks [{backend}]",unit="block",leave=False):
        fit=fit_geometry_block(Z,s,e,horizons,ridge_alpha,min_rows=min_rows,prefer_cuda=prefer_cuda)
        seg=stress_df["stress"].reindex(idx[s:e]).astype(float)
        fits.append((label,s,e,phase,fit,float(seg.median()),float(seg.max())))

    # Baseline uses the earliest quiet pre-shock blocks; never the shock-adjacent block by default.
    pre=[x for x in fits if x[3]=="pre"]
    base_candidates=pre[:max(baseline_blocks,1)]
    Bminus=_normalize_mean([x[4].B for x in base_candidates])
    baseline_stress=float(np.nanmedian([x[5] for x in base_candidates]))

    rows=[]
    for label,s,e,phase,fit,smed,smax in fits:
        B=_align(fit.B,Bminus)
        D=float(np.linalg.norm(B-Bminus)) # B and Bminus are unit Frobenius norm
        center=(s+e-1)//2
        row={
            "event_id":event.event_id,"block":label,"phase":phase,"start":idx[s],"end":idx[e-1],
            "center":idx[center],"center_pos":center,"stress_median":smed,"stress_max":smax,
            "D_B":D,"factorization_fraction":fit.factorization_fraction,"loo_factorization_fraction":fit.loo_factorization_fraction,
            "amplitude":float(np.median(np.abs(fit.g))),
        }
        row.update({f"g_h{h}":float(g) for h,g in zip(horizons,fit.g)})
        rows.append(row)
    path=pd.DataFrame(rows)

    pre_path=path[path.phase=="pre"]
    post_path=path[path.phase=="post"]
    preS=[]; preD=[]; postS=[]; postD=[]
    for _,r in path.iterrows():
        s0=int(idx.get_loc(r.start)); e0=int(idx.get_loc(r.end))+1
        ss=stress_df["stress"].reindex(idx[s0:e0]).to_numpy(float)
        if r.phase=="pre": preS.extend(ss.tolist()); preD.extend([float(r.D_B)]*len(ss))
        elif r.phase=="post": postS.extend(ss.tolist()); postD.extend([float(r.D_B)]*len(ss))
    H,Hgap,Hspan=matched_hysteresis_area(preS,preD,postS,postD)
    shock=path[path.phase=="shock"].iloc[0]
    D0=float(shock.D_B); half=0.5*D0
    postD=post_path.D_B.to_numpy(float)
    rec_block=_first_sustained_below(postD,half,0,1)
    tauB_censor_bound=float(n_post*block_size)
    tauB_observed=rec_block is not None
    tauB_right_censored=not tauB_observed
    if tauB_right_censored:
        # No structural half-recovery was observed at any post-shock block through
        # the final block center. Keep the point estimate missing and carry the
        # scientifically correct lower bound instead of fabricating tau_B=bound+1.
        tauB=np.nan
        tauB_lower_bound=tauB_censor_bound
    else:
        rec_center=int(post_path.iloc[rec_block].center_pos)
        tauB=float(rec_center-int(shock.center_pos))
        tauB_lower_bound=tauB
    tauV=_daily_vol_half_life(stress_df["stress"].reindex(idx),peak,baseline_stress,consecutive=5,max_post=n_post*block_size)
    tauV_observed=bool(np.isfinite(tauV))

    tau_gap=float(tauB-tauV) if tauB_observed and tauV_observed else np.nan
    tau_gap_lower_bound=float(tauB_lower_bound-tauV) if tauV_observed else np.nan
    # The ordering is identified either by two exact observations or, under
    # right-censoring of tau_B, whenever tau_V is no larger than the lower bound.
    tau_order_identified=bool(
        (tauB_observed and tauV_observed)
        or (tauB_right_censored and tauV_observed and tauV<=tauB_lower_bound)
    )
    tauB_gt_tauV=bool(
        (tauB_observed and tauV_observed and tauB>tauV)
        or (tauB_right_censored and tauV_observed and tauV<=tauB_lower_bound)
    ) if tau_order_identified else False

    summary={
        "event_id":event.event_id,"peak_date":event.peak_date,"peak_stress":event.peak_stress,
        "D_shock":D0,"H_area":H,"H_mean_gap":Hgap,"H_stress_overlap":Hspan,
        "tau_B_sessions":tauB,"tau_V_sessions":tauV,"tau_gap_sessions":tau_gap,
        "tau_B_observed":bool(tauB_observed),
        "tau_B_right_censored":bool(tauB_right_censored),
        "tau_B_lower_bound_sessions":float(tauB_lower_bound),
        "tau_V_observed":bool(tauV_observed),
        "tau_gap_lower_bound_sessions":tau_gap_lower_bound,
        "tau_order_identified":bool(tau_order_identified),
        "tau_B_gt_tau_V_identified":bool(tauB_gt_tauV),
        "baseline_stress":baseline_stress,
    }
    return path,summary


def _bootstrap_median_ci(x: np.ndarray, reps: int=10000, seed: int=20260816) -> list[float]:
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<2: return [np.nan,np.nan]
    rng=np.random.default_rng(seed)
    vals=np.empty(reps,float)
    for b in progress(range(reps),total=reps,desc="bootstrap H4",unit="rep",leave=False): vals[b]=np.median(rng.choice(x,size=len(x),replace=True))
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]


def aggregate_h4(event_summaries: pd.DataFrame) -> dict:
    out={"n_events":int(len(event_summaries))}
    H=event_summaries["H_mean_gap"].to_numpy(float); H=H[np.isfinite(H)]
    gap=event_summaries["tau_gap_sessions"].to_numpy(float); gap=gap[np.isfinite(gap)]
    out["median_H_mean_gap"]=float(np.median(H)) if len(H) else np.nan
    out["median_H_ci95"]=_bootstrap_median_ci(H)
    out["fraction_H_positive"]=float(np.mean(H>0)) if len(H) else np.nan
    out["sign_H_greater_p"]=float(stats.binomtest(int(np.sum(H>0)),len(H),0.5,alternative="greater").pvalue) if len(H) else np.nan
    if len(H)>=3:
        try: out["wilcoxon_H_greater_p"]=float(stats.wilcoxon(H,alternative="greater",zero_method="wilcox").pvalue)
        except ValueError: out["wilcoxon_H_greater_p"]=np.nan
    else: out["wilcoxon_H_greater_p"]=np.nan

    # Legacy exact-gap summaries remain exact-only. They are intentionally NaN
    # when tau_B is not point observed; right-censored events must not be
    # converted to invented values such as 505 sessions.
    out["median_tau_gap_sessions"]=float(np.median(gap)) if len(gap) else np.nan
    out["median_tau_gap_ci95"]=_bootstrap_median_ci(gap,seed=20260817)
    out["fraction_tauB_gt_tauV"]=float(np.mean(gap>0)) if len(gap) else np.nan
    if len(gap)>=3:
        try: out["wilcoxon_tau_gap_greater_p"]=float(stats.wilcoxon(gap,alternative="greater",zero_method="wilcox").pvalue)
        except ValueError: out["wilcoxon_tau_gap_greater_p"]=np.nan
    else: out["wilcoxon_tau_gap_greater_p"]=np.nan

    # Censoring-aware secondary H4 endpoint.
    n=len(event_summaries)
    tauB_obs=event_summaries.get("tau_B_observed",pd.Series(False,index=event_summaries.index,dtype="boolean")).astype("boolean").fillna(False).to_numpy(dtype=bool)
    tauB_cens=event_summaries.get("tau_B_right_censored",pd.Series(False,index=event_summaries.index,dtype="boolean")).astype("boolean").fillna(False).to_numpy(dtype=bool)
    order_id=event_summaries.get("tau_order_identified",pd.Series(False,index=event_summaries.index,dtype="boolean")).astype("boolean").fillna(False).to_numpy(dtype=bool)
    gt_id=event_summaries.get("tau_B_gt_tau_V_identified",pd.Series(False,index=event_summaries.index,dtype="boolean")).astype("boolean").fillna(False).to_numpy(dtype=bool)
    lb=pd.to_numeric(event_summaries.get("tau_gap_lower_bound_sessions",pd.Series(np.nan,index=event_summaries.index)),errors="coerce").to_numpy(float)
    identified_lb=lb[order_id & np.isfinite(lb)]

    out["tau_B_observed_fraction"]=float(np.mean(tauB_obs)) if n else np.nan
    out["tau_B_right_censored_fraction"]=float(np.mean(tauB_cens)) if n else np.nan
    out["n_tau_order_identified"]=int(np.sum(order_id))
    out["fraction_tauB_gt_tauV_identified"]=float(np.mean(gt_id[order_id])) if np.any(order_id) else np.nan
    out["median_tau_gap_lower_bound_sessions"]=float(np.median(identified_lb)) if len(identified_lb) else np.nan
    out["min_tau_gap_lower_bound_sessions"]=float(np.min(identified_lb)) if len(identified_lb) else np.nan
    # A sign test is valid under censoring because it uses only orderings whose
    # sign is mathematically identified; magnitudes of censored gaps are not used.
    out["sign_tau_gap_greater_p"]=float(
        stats.binomtest(int(np.sum(gt_id[order_id])),int(np.sum(order_id)),0.5,alternative="greater").pvalue
    ) if np.any(order_id) else np.nan
    out["tau_gap_inference"]="sign-test with right-censoring; exact Wilcoxon uses observed gaps only"
    return out
