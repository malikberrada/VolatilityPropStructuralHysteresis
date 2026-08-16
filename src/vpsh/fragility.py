from __future__ import annotations
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
from .runtime import progress


def _corr_metrics(block: np.ndarray, min_assets: int=10) -> tuple[float,float]:
    good=np.isfinite(block).mean(axis=0)>=0.95
    B=block[:,good]
    if B.shape[1]<min_assets: return np.nan,np.nan
    B=B[np.isfinite(B).all(axis=1)]
    if B.shape[0]<5: return np.nan,np.nan
    B=B-B.mean(axis=0,keepdims=True)
    sd=B.std(axis=0,ddof=1); keep=sd>1e-12; B=B[:,keep]; sd=sd[keep]
    if B.shape[1]<min_assets: return np.nan,np.nan
    Z=B/sd; n=Z.shape[1]; T=Z.shape[0]
    row_sum=Z.sum(axis=1)
    off=(np.sum(row_sum**2)-np.sum(Z**2))/(T-1)
    avg=float(off/(n*(n-1)))
    G=(Z@Z.T)/(T-1)
    ev=np.linalg.eigvalsh(G)
    lead=float(ev[-1]/max(ev.sum(),1e-12))
    return avg,lead


def future_fragility_targets(returns: pd.DataFrame, positions: np.ndarray, horizon: int=21, z_tail: float=2.5, breadth: float=0.10) -> pd.DataFrame:
    R=returns.to_numpy(float); T,N=R.shape; rec=[]
    for p in progress(positions,total=len(positions),desc="future fragility targets",unit="window",leave=False):
        p=int(p)
        if p<252 or p+1+horizon>T: continue
        fut=R[p+1:p+1+horizon]
        avg,lead=_corr_metrics(fut)
        hist=R[p-251:p+1]
        sd=np.nanstd(hist,axis=0,ddof=1)
        valid=np.isfinite(sd)&(sd>1e-12)
        if valid.sum()>=10:
            hit=(fut[:,valid] < (-z_tail*sd[valid][None,:]))
            frac=np.nanmean(hit,axis=1)
            coext=float(np.nanmax(frac)>=breadth)
        else: coext=np.nan
        rec.append({"position":p,"future_avg_corr":avg,"future_lambda1_share":lead,"future_coextreme":coext})
    return pd.DataFrame(rec)


def build_scar_dataset(
    rolling_geometry: pd.DataFrame,
    rolling_B_path: str,
    B_star: np.ndarray,
    stress_df: pd.DataFrame,
    returns: pd.DataFrame,
    market_returns: pd.Series,
    outcome_horizon: int=21,
) -> pd.DataFrame:
    mm=np.load(rolling_B_path,mmap_mode="r")
    rg=rolling_geometry.reset_index(drop=True).copy()
    scars=[]
    for k in progress(range(len(rg)),total=len(rg),desc="structural scar",unit="window",leave=False):
        B=np.asarray(mm[k],dtype=np.float32)
        if float(np.vdot(B,B_star))<0: B=-B
        scars.append(float(np.linalg.norm(B-B_star)))
    rg["scar"]=scars
    dep=_trailing_dependency_at_positions(returns,rg.position.to_numpy(int),window=21)
    targets=future_fragility_targets(returns,rg.position.to_numpy(int),horizon=outcome_horizon)
    rows=rg[["position","date","scar"]].merge(dep,on="position",how="left").merge(targets,on="position",how="left")
    idx=returns.index
    S=stress_df["stress"].reindex(idx).to_numpy(float)
    normal=stress_df["normal_threshold"].reindex(idx).to_numpy(float)
    mr=market_returns.reindex(idx).to_numpy(float)
    m5=pd.Series(mr,index=idx).rolling(5,min_periods=3).sum().to_numpy(float)
    pos=rows.position.to_numpy(int)
    rows["stress"]=S[pos]; rows["normal_threshold"]=normal[pos]; rows["market_return_1d"]=mr[pos]; rows["market_return_5d"]=m5[pos]
    rows["stress_normalized"]=(rows.stress<=rows.normal_threshold).astype(float)
    return rows


def _trailing_dependency_at_positions(returns: pd.DataFrame, positions: np.ndarray, window: int=21) -> pd.DataFrame:
    R=returns.to_numpy(float); rec=[]
    for p in progress(positions,total=len(positions),desc="dependency features",unit="window",leave=False):
        p=int(p); lo=max(0,p-window+1)
        avg,lead=_corr_metrics(R[lo:p+1])
        rec.append({"position":p,"current_avg_corr":avg,"current_lambda1_share":lead})
    return pd.DataFrame(rec)


def _moving_block_bootstrap_mean(x: np.ndarray, block_len: int=10, reps: int=1000, seed: int=12345) -> dict:
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    n=len(x)
    if n<5: return {"ci95":[np.nan,np.nan],"p_one_sided":np.nan}
    block_len=max(1,min(block_len,n))
    rng=np.random.default_rng(seed); vals=np.empty(reps,float)
    starts=np.arange(n)
    for b in progress(range(reps),total=reps,desc="bootstrap MSE",unit="rep",leave=False):
        out=[]
        while len(out)<n:
            st=int(rng.choice(starts)); out.extend(x[(st+np.arange(block_len))%n].tolist())
        vals[b]=np.mean(out[:n])
    return {"ci95":[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))],"p_one_sided":float((1+np.sum(vals<=0))/(reps+1))}


def _moving_block_bootstrap_auc_delta(y,p0,p1,block_len: int=10,reps: int=1000,seed: int=54321) -> dict:
    y=np.asarray(y,int); p0=np.asarray(p0,float); p1=np.asarray(p1,float); n=len(y)
    if n<10 or len(np.unique(y))<2: return {"ci95":[np.nan,np.nan],"p_one_sided":np.nan}
    rng=np.random.default_rng(seed); vals=[]; starts=np.arange(n); block_len=max(1,min(block_len,n))
    for _ in progress(range(reps),total=reps,desc="bootstrap AUC",unit="rep",leave=False):
        ix=[]
        while len(ix)<n:
            st=int(rng.choice(starts)); ix.extend(((st+np.arange(block_len))%n).tolist())
        ix=np.asarray(ix[:n],int)
        if len(np.unique(y[ix]))<2: continue
        vals.append(roc_auc_score(y[ix],p1[ix])-roc_auc_score(y[ix],p0[ix]))
    if not vals: return {"ci95":[np.nan,np.nan],"p_one_sided":np.nan}
    vals=np.asarray(vals,float)
    return {"ci95":[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))],"p_one_sided":float((1+np.sum(vals<=0))/(len(vals)+1))}


def _bootstrap_block_len_from_positions(positions: np.ndarray, outcome_horizon: int, minimum: int=5) -> int:
    pos=np.asarray(positions,int)
    if len(pos)<2:
        return int(minimum)
    step=float(np.nanmedian(np.diff(pos)))
    if not np.isfinite(step) or step<=0:
        step=1.0
    # At least one full target-overlap span in sample units, plus a small cushion.
    return int(max(minimum, math.ceil(outcome_horizon/step)+1))


def _first_regression_oos_start(pos: np.ndarray, min_train: int, outcome_horizon: int) -> int | None:
    pos=np.asarray(pos,int)
    for i in range(1,len(pos)):
        cutoff=pos[i]-outcome_horizon
        n_train=int(np.sum(pos[:i] < cutoff))
        if n_train>=min_train:
            return i
    return None


def _first_classification_oos_start(pos: np.ndarray, y: np.ndarray, min_train: int, min_class_train: int, outcome_horizon: int) -> int | None:
    pos=np.asarray(pos,int); y=np.asarray(y,int)
    for i in range(1,len(pos)):
        cutoff=pos[i]-outcome_horizon
        tr=np.flatnonzero(pos[:i] < cutoff)
        if len(tr)<min_train:
            continue
        counts=np.bincount(y[tr],minlength=2)
        if counts.min()>=min_class_train:
            return i
    return None


def _base_predictors(df: pd.DataFrame) -> list[str]:
    base=["stress","current_avg_corr","current_lambda1_share","market_return_1d","market_return_5d"]
    # Shock recency is included in BOTH M0 and M1 when available. This prevents
    # Scar from winning merely because it proxies time elapsed since the last shock.
    if "log_sessions_since_shock" in df.columns:
        base.append("log_sessions_since_shock")
    return base


def purged_walk_forward_incremental(
    df: pd.DataFrame,
    target: str,
    outcome_horizon: int,
    test_block: int=30,
    min_train: int=100,
    alpha: float=10.0,
    min_oos: int=60,
    bootstrap_reps: int=1000,
) -> dict:
    """Compare M0 vs M1 with expanding, target-overlap-purged walk-forward OOS blocks.

    Unlike the earlier implementation, the final test block may be partial. The first
    OOS fold is chosen by *actual purged training count*, not by raw row index.
    """
    base=_base_predictors(df)
    full=base+["scar"]
    use=df.dropna(subset=base+["scar",target]).sort_values("position").reset_index(drop=True)
    eligible_n=int(len(use))
    if eligible_n<=min_train:
        return {"eligible_n":eligible_n,"n":0,"error":"insufficient eligible rows before OOS"}
    y=use[target].to_numpy(float); pos=use.position.to_numpy(int)
    first=_first_regression_oos_start(pos,min_train,outcome_horizon)
    if first is None:
        return {"eligible_n":eligible_n,"n":0,"error":"no purged split reaches min_train"}
    preds0=np.full(len(use),np.nan); preds1=np.full(len(use),np.nan)
    starts=list(range(first,len(use),max(1,int(test_block))))
    used_folds=0; initial_train=None
    X0=use[base].to_numpy(float); X1=use[full].to_numpy(float)
    for test_start in progress(starts,total=len(starts),desc=f"OOS {target}",unit="fold",leave=False):
        test_end=min(len(use),test_start+test_block)
        cutoff=pos[test_start]-outcome_horizon
        train=np.flatnonzero(pos[:test_start] < cutoff)
        if len(train)<min_train:
            continue
        if initial_train is None: initial_train=int(len(train))
        test=np.arange(test_start,test_end)
        for X,out in ((X0,preds0),(X1,preds1)):
            sc=StandardScaler().fit(X[train]); Xt=sc.transform(X[train]); Xv=sc.transform(X[test])
            model=Ridge(alpha=alpha).fit(Xt,y[train])
            out[test]=model.predict(Xv)
        used_folds+=1
    good=np.isfinite(preds0)&np.isfinite(preds1)
    n_oos=int(good.sum())
    if n_oos<min_oos:
        return {
            "eligible_n":eligible_n,"n":n_oos,"min_oos_required":int(min_oos),
            "first_oos_row":int(first),"initial_purged_train":initial_train,"n_folds":int(used_folds),
            "error":"insufficient OOS predictions"
        }
    e0=(y[good]-preds0[good])**2; e1=(y[good]-preds1[good])**2
    delta=e0-e1
    block_len=_bootstrap_block_len_from_positions(pos[good],outcome_horizon)
    boot=_moving_block_bootstrap_mean(delta,block_len=block_len,reps=int(bootstrap_reps))
    corr=np.corrcoef(use.loc[good,"scar"].to_numpy(float),y[good])[0,1] if n_oos>=3 else np.nan
    return {
        "eligible_n":eligible_n,"n":n_oos,"n_folds":int(used_folds),
        "first_oos_row":int(first),"initial_purged_train":initial_train,
        "bootstrap_block_len_samples":int(block_len),
        "mse_M0":float(np.mean(e0)),"mse_M1":float(np.mean(e1)),
        "delta_MSE_M0_minus_M1":float(np.mean(delta)),
        "delta_MSE_ci95":boot["ci95"],"delta_MSE_p_one_sided":boot["p_one_sided"],
        "relative_MSE_improvement":float((np.mean(e0)-np.mean(e1))/max(np.mean(e0),1e-30)),
        "corr_scar_target":float(corr),
    }


def purged_walk_forward_coextreme(
    df: pd.DataFrame,
    outcome_horizon: int,
    test_block: int=30,
    min_train: int=100,
    C: float=0.5,
    min_oos: int=60,
    min_class_train: int=5,
    min_class_oos: int=5,
    bootstrap_reps: int=1000,
) -> dict:
    target="future_coextreme"; base=_base_predictors(df); full=base+["scar"]
    use=df.dropna(subset=full+[target]).sort_values("position").reset_index(drop=True)
    eligible_n=int(len(use))
    if eligible_n<=min_train:
        return {"eligible_n":eligible_n,"n":0,"error":"insufficient eligible classification rows before OOS"}
    y=use[target].to_numpy(int); pos=use.position.to_numpy(int)
    if len(np.unique(y))<2:
        return {"eligible_n":eligible_n,"n":0,"positive_n":int(y.sum()),"error":"single target class in eligible sample"}
    first=_first_classification_oos_start(pos,y,min_train,min_class_train,outcome_horizon)
    if first is None:
        counts=np.bincount(y,minlength=2)
        return {"eligible_n":eligible_n,"n":0,"class_counts":counts.tolist(),"error":"no purged split has enough observations in both classes"}
    p0=np.full(len(use),np.nan); p1=np.full(len(use),np.nan)
    starts=list(range(first,len(use),max(1,int(test_block))))
    X0=use[base].to_numpy(float); X1=use[full].to_numpy(float)
    used_folds=0; initial_train=None
    for ts in progress(starts,total=len(starts),desc="OOS co-extreme",unit="fold",leave=False):
        te=min(len(use),ts+test_block); cutoff=pos[ts]-outcome_horizon; tr=np.flatnonzero(pos[:ts]<cutoff); tei=np.arange(ts,te)
        if len(tr)<min_train: continue
        counts=np.bincount(y[tr],minlength=2)
        if counts.min()<min_class_train: continue
        if initial_train is None: initial_train=int(len(tr))
        for X,out in ((X0,p0),(X1,p1)):
            sc=StandardScaler().fit(X[tr])
            m=LogisticRegression(C=C,max_iter=2000,class_weight="balanced").fit(sc.transform(X[tr]),y[tr])
            out[tei]=m.predict_proba(sc.transform(X[tei]))[:,1]
        used_folds+=1
    good=np.isfinite(p0)&np.isfinite(p1)
    n_oos=int(good.sum()); counts_oos=np.bincount(y[good],minlength=2) if n_oos else np.array([0,0])
    if n_oos<min_oos or counts_oos.min()<min_class_oos:
        return {
            "eligible_n":eligible_n,"n":n_oos,"class_counts_oos":counts_oos.tolist(),
            "min_oos_required":int(min_oos),"min_class_oos_required":int(min_class_oos),
            "first_oos_row":int(first),"initial_purged_train":initial_train,"n_folds":int(used_folds),
            "error":"insufficient OOS classification rows/classes"
        }
    auc0=float(roc_auc_score(y[good],p0[good])); auc1=float(roc_auc_score(y[good],p1[good]))
    block_len=_bootstrap_block_len_from_positions(pos[good],outcome_horizon)
    boot=_moving_block_bootstrap_auc_delta(y[good],p0[good],p1[good],block_len=block_len,reps=int(bootstrap_reps))
    return {
        "eligible_n":eligible_n,"n":n_oos,"n_folds":int(used_folds),
        "first_oos_row":int(first),"initial_purged_train":initial_train,
        "class_counts_oos":counts_oos.tolist(),"positive_rate_oos":float(np.mean(y[good])),
        "bootstrap_block_len_samples":int(block_len),
        "auc_M0":auc0,"auc_M1":auc1,"delta_AUC":float(auc1-auc0),
        "delta_AUC_ci95":boot["ci95"],"delta_AUC_p_one_sided":boot["p_one_sided"],
        "logloss_M0":float(log_loss(y[good],p0[good],labels=[0,1])),"logloss_M1":float(log_loss(y[good],p1[good],labels=[0,1])),
    }
