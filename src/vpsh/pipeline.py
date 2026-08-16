from __future__ import annotations
import json
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from scipy import stats
from .data import load_universe,download_ohlcv,extract_field,select_balanced_assets
from .features import range_log_vol,build_market_residual_panel,market_stress,close_returns,neutral_fill_short_gaps
from .operators import select_ridge_alphas,estimate_rolling_geometry,operator_rank_stats,fit_horizon_decay
from .hysteresis import detect_events,analyze_event_blocks,aggregate_h4
from .fragility import build_scar_dataset,purged_walk_forward_incremental,purged_walk_forward_coextreme
from .native import backend_info
from .runtime import get_logger, log_backend, progress, selected_backend, set_run_log
from .plots import make_all_figures


def _jsonable(x):
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,)): return float(x)
    if isinstance(x,(pd.Timestamp,)): return x.isoformat()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,dict): return {str(k):_jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [_jsonable(v) for v in x]
    return x


def _write_json(path: Path,obj): path.write_text(json.dumps(_jsonable(obj),indent=2,allow_nan=True),encoding="utf-8")


def _mean_geometry(mm, rows: np.ndarray) -> np.ndarray:
    if len(rows)==0: raise ValueError("no rows for baseline geometry")
    ref=np.asarray(mm[int(rows[0])],dtype=np.float64); acc=np.zeros_like(ref)
    for r in rows:
        B=np.asarray(mm[int(r)],dtype=np.float64)
        if np.vdot(B,ref)<0: B=-B
        acc+=B
    return (acc/np.linalg.norm(acc)).astype(np.float32)




def _sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def _write_manifest(out: Path, config_path: Path, universe_path: Path, market: str, assets: list[str], benchmark: str):
    cache_files=sorted((out/"cache").glob("*.parquet"))
    manifest={
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "market":market.upper(),"benchmark":benchmark,
        "config_sha256":_sha256_file(config_path),
        "universe_sha256":_sha256_file(universe_path),
        "selected_assets_sha256":hashlib.sha256("\n".join(assets).encode()).hexdigest(),
        "selected_assets_count":len(assets),
        "cache_sha256":{p.name:_sha256_file(p) for p in cache_files},
        "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"yfinance":getattr(yf,"__version__","unknown"),
        "backend":backend_info(),
    }
    _write_json(out/"study_manifest.json",manifest)

def run_market(config_path: str|Path, universe_path: str|Path, market: str, out_dir: str|Path) -> dict:
    config_path=Path(config_path); universe_path=Path(universe_path)
    cfg=yaml.safe_load(config_path.read_text(encoding="utf-8"))
    g=cfg["global"]; mc=cfg["markets"][market.upper()]
    out=Path(out_dir)
    # Prevent accidental cross-market overwrites (e.g. JAPAN -> runs/us).
    existing_summary=out/"summary.json"
    if existing_summary.exists():
        try:
            existing_market=str(json.loads(existing_summary.read_text(encoding="utf-8")).get("market","")).upper()
        except Exception:
            existing_market=""
        if existing_market and existing_market!=market.upper():
            raise RuntimeError(
                f"output directory {out} belongs to market={existing_market}, "
                f"refusing market={market.upper()} overwrite; choose a market-specific --out directory"
            )
    out.mkdir(parents=True,exist_ok=True); (out/"cache").mkdir(exist_ok=True)
    logger=get_logger()
    set_run_log(str(out/"run.log"))
    prefer_cuda=bool(g.get("prefer_cuda",True))
    runtime_backend=log_backend(prefer_cuda,market=market)
    _write_json(out/"backend.json",runtime_backend)
    logger.info("[%s] start | role=%s | output=%s",market.upper(),mc["role"],out)

    universe=load_universe(universe_path,market)
    benchmark=str(mc["benchmark"])
    logger.info("[%s] universe candidates=%d | benchmark=%s",market.upper(),len(universe),benchmark)
    logger.info("[%s] stage 1/9: downloading/caching OHLCV",market.upper())
    raw=download_ohlcv(
        list(dict.fromkeys(universe+[benchmark])),start=g["download_start"],end=g.get("download_end"),cache_dir=out/"cache",
        chunk_size=int(g["download_chunk_size"]),retries=int(g["download_retries"]),threads=int(g["download_threads"]),pause=float(g["download_pause"]),
        auto_adjust=True,repair=True,
        audit_path=out/"download_audit.csv",
        strict_unresolved=(str(mc.get("role","")).lower()=="locked_confirmatory"),
        individual_retries=int(g.get("download_individual_retries",4)),
    )
    close=extract_field(raw,"Close").reindex(columns=universe)
    volume=extract_field(raw,"Volume").reindex(columns=universe)
    assets=select_balanced_assets(close,volume,mc["calibration_start"],mc["calibration_end"],min_coverage=float(g["min_calibration_coverage"]),max_assets=int(g["max_assets"]),method=str(mc.get("selection_method","coverage")))
    if len(assets)<int(g["min_assets"]): raise RuntimeError(f"only {len(assets)} balanced assets survived; need >= {g['min_assets']}")
    logger.info("[%s] selected balanced assets=%d (max=%d)",market.upper(),len(assets),int(g["max_assets"]))
    logger.info("[%s] stage 2/9: volatility + residualization + stress features",market.upper())
    pd.Series(assets,name="ticker").to_csv(out/"selected_assets.csv",index=False)
    _write_manifest(out,config_path,universe_path,market,assets,benchmark)

    lv=range_log_vol(raw,assets,prefer_cuda=prefer_cuda)
    mkt_lv=range_log_vol(raw,[benchmark],prefer_cuda=prefer_cuda)[benchmark]
    x,z=build_market_residual_panel(
        lv,mkt_lv,residual_window=int(g["residual_window"]),residual_min_obs=int(g["residual_min_obs"]),
        z_window=int(g["z_window"]),z_min_obs=int(g["z_min_obs"]),clip=float(g["z_clip"]),
    )
    z,gapdiag=neutral_fill_short_gaps(z,max_gap=int(g.get("neutral_fill_max_gap",3)))
    _write_json(out/"neutral_fill_diagnostics.json",gapdiag)
    stress=market_stress(
        mkt_lv,lookback=int(g["stress_lookback"]),min_obs=int(g["stress_min_obs"]),
        threshold_lookback=int(g["event_threshold_lookback"]),threshold_min_obs=int(g["event_threshold_min_obs"]),q=float(g["event_quantile"]),
    )
    ret=close_returns(raw,assets)
    mkt_ret=close_returns(raw,[benchmark])[benchmark]
    lv.to_parquet(out/"log_range_vol.parquet"); x.to_parquet(out/"idiosyncratic_logvol.parquet"); z.to_parquet(out/"z_idiosyncratic_logvol.parquet"); stress.to_parquet(out/"market_stress.parquet")

    horizons=[int(h) for h in g["horizons"]]
    logger.info("[%s] stage 3/9: ridge calibration for horizons=%s",market.upper(),horizons)
    event_horizons=[int(h) for h in g.get("event_horizons",horizons)]
    alphas,cv=select_ridge_alphas(
        z,horizons,mc["calibration_start"],mc["calibration_end"],operator_window=int(g["operator_window"]),validation_size=int(g["ridge_validation_size"]),
        alpha_grid=[float(a) for a in g["ridge_alpha_grid"]],n_anchors=int(g["ridge_cv_anchors"]),min_rows=int(g["operator_min_rows"]),prefer_cuda=prefer_cuda,
    )
    _write_json(out/"ridge_alpha.json",alphas); cv.to_parquet(out/"ridge_cv.parquet",index=False)

    # H3/H4 use a smaller frozen core so each non-overlapping event block has enough time observations
    # relative to network dimension. This core is selected from the already ex-ante-ranked asset list.
    logger.info("[%s] stage 4/9: event-core ridge calibration",market.upper())
    event_n=min(int(g.get("event_core_assets",60)),len(assets))
    event_assets=assets[:event_n]
    pd.Series(event_assets,name="ticker").to_csv(out/"event_core_assets.csv",index=False)
    z_event=z[event_assets]
    event_alphas,event_cv=select_ridge_alphas(
        z_event,event_horizons,mc["calibration_start"],mc["calibration_end"],operator_window=int(g["operator_window"]),validation_size=int(g["ridge_validation_size"]),
        alpha_grid=[float(a) for a in g["ridge_alpha_grid"]],n_anchors=int(g["ridge_cv_anchors"]),min_rows=min(int(g["operator_min_rows"]),max(80,event_n)),prefer_cuda=prefer_cuda,
    )
    _write_json(out/"event_ridge_alpha.json",event_alphas); event_cv.to_parquet(out/"event_ridge_cv.parquet",index=False)

    logger.info("[%s] stage 5/9: causal rolling propagation operators",market.upper())
    rg,bpath=estimate_rolling_geometry(
        z,horizons,alphas,window=int(g["operator_window"]),step=int(g["rolling_step"]),out_dir=out/"rolling",
        start=mc["calibration_start"],end=g.get("study_end"),min_rows=int(g["operator_min_rows"]),prefer_cuda=prefer_cuda,
    )
    # Frozen calm attractor B*: only pre-study rolling windows with normal stress.
    S=stress["stress"].reindex(pd.to_datetime(rg.date)).to_numpy(float)
    normal=stress["normal_threshold"].reindex(pd.to_datetime(rg.date)).to_numpy(float)
    pre=pd.to_datetime(rg.date)<pd.Timestamp(mc["study_start"])
    calm=pre & np.isfinite(S)&np.isfinite(normal)&(S<=normal)
    rows=np.flatnonzero(calm)
    if len(rows)<5: rows=np.flatnonzero(pre)
    mm=np.load(bpath,mmap_mode="r")
    Bstar=_mean_geometry(mm,rows)
    np.save(out/"B_star.npy",Bstar)
    h1=operator_rank_stats(Bstar)
    h2=fit_horizon_decay(rg.loc[rows],horizons)
    h2["median_factorization_fraction_calm"]=float(np.nanmedian(rg.loc[rows,"factorization_fraction"]))
    h2["median_LOO_factorization_fraction_calm"]=float(np.nanmedian(rg.loc[rows,"loo_factorization_fraction"]))
    _write_json(out/"H1_low_dimensionality.json",h1); _write_json(out/"H2_horizon_factorization.json",h2)

    logger.info("[%s] stage 6/9: detecting and analyzing shock events",market.upper())
    events=[e for e in detect_events(stress,refractory=int(g["event_refractory"]),min_pre=int(g["event_min_pre"]),min_post=int(g["event_min_post"])) if e.peak_date>=pd.Timestamp(mc["study_start"])]
    if g.get("study_end"):
        events=[e for e in events if e.peak_date<=pd.Timestamp(g["study_end"])]
    _write_json(out/"events.json",[e.__dict__ for e in events])
    logger.info("[%s] detected events=%d",market.upper(),len(events))
    paths=[]; sums=[]
    for e in progress(events,total=len(events),desc=f"{market.upper()} shock events",unit="event"):
        try:
            p,s=analyze_event_blocks(
                z_event,stress,e,event_horizons,event_alphas,block_size=int(g["event_block_size"]),n_pre=int(g["event_n_pre"]),n_post=int(g["event_n_post"]),
                baseline_blocks=int(g["event_baseline_blocks"]),min_rows=int(g["event_block_min_rows"]),prefer_cuda=prefer_cuda,
            )
            paths.append(p); sums.append(s)
        except ValueError as exc:
            sums.append({"event_id":e.event_id,"peak_date":e.peak_date,"peak_stress":e.peak_stress,"error":str(exc)})
    pathdf=pd.concat(paths,ignore_index=True) if paths else pd.DataFrame()
    sumdf=pd.DataFrame(sums)
    if len(pathdf): pathdf.to_parquet(out/"event_block_paths.parquet",index=False)
    sumdf.to_csv(out/"event_summaries.csv",index=False)
    valid=sumdf[~sumdf.get("H_mean_gap",pd.Series(index=sumdf.index,dtype=float)).isna()].copy() if len(sumdf) else pd.DataFrame()
    h4=aggregate_h4(valid) if len(valid) else {"n_events":0}
    if len(valid):
        logger.info(
            "[%s] H4 tau censoring | B_observed=%.3f | B_right_censored=%.3f | order_identified=%d/%d | median_gap_lower_bound=%s | sign_p=%s",
            market.upper(),
            h4.get("tau_B_observed_fraction",np.nan),
            h4.get("tau_B_right_censored_fraction",np.nan),
            int(h4.get("n_tau_order_identified",0)),
            int(h4.get("n_events",0)),
            f">{h4['median_tau_gap_lower_bound_sessions']:.3f}" if np.isfinite(h4.get("median_tau_gap_lower_bound_sessions",np.nan)) else "NA",
            f"{h4['sign_tau_gap_greater_p']:.8g}" if np.isfinite(h4.get("sign_tau_gap_greater_p",np.nan)) else "NA",
        )
    # H3: shock geometry deformation vs each event's pre-block deformation.
    h3={"n_events":0,"median_D_shock":np.nan,"median_shock_minus_pre_D":np.nan,"wilcoxon_shock_gt_pre_p":np.nan}
    if len(pathdf):
        dshock=pathdf[pathdf.phase=="shock"].set_index("event_id").D_B
        dpre=pathdf[pathdf.phase=="pre"].groupby("event_id").D_B.median()
        common=dshock.index.intersection(dpre.index); delta=(dshock.loc[common]-dpre.loc[common]).to_numpy(float)
        h3={"n_events":int(len(delta)),"median_D_shock":float(np.median(dshock.loc[common])) if len(delta) else np.nan,"median_shock_minus_pre_D":float(np.median(delta)) if len(delta) else np.nan,"wilcoxon_shock_gt_pre_p":np.nan}
        if len(delta)>=3:
            try: h3["wilcoxon_shock_gt_pre_p"]=float(stats.wilcoxon(delta,alternative="greater").pvalue)
            except ValueError: h3["wilcoxon_shock_gt_pre_p"]=np.nan
    _write_json(out/"H3_shock_deformation.json",h3)
    _write_json(out/"H4_structural_hysteresis.json",h4)

    # H5 uses the causal rolling operator only as a predictor; H4 never uses it for the primary timing result.
    logger.info("[%s] stage 7/9: structural scar and future fragility targets",market.upper())
    scar=build_scar_dataset(rg,str(bpath),Bstar,stress,ret,mkt_ret,outcome_horizon=int(g["fragility_horizon"]))
    if events:
        event_pairs=[(int(ret.index.get_indexer([e.peak_date],method="nearest")[0]),e.event_id) for e in events]
        pos=scar.position.to_numpy(int); days=np.full(len(pos),np.inf); last_event=np.full(len(pos),"",dtype=object)
        for q,eid in event_pairs:
            m=pos>=q; d=pos-q; better=m&(d<days); days[better]=d[better]; last_event[better]=eid
        scar["sessions_since_shock"]=days
        scar["last_shock_id"]=last_event
        scar["has_prior_shock"]=np.isfinite(days).astype(int)
    else:
        scar["sessions_since_shock"]=np.inf; scar["last_shock_id"]=""; scar["has_prior_shock"]=0
    scar["log_sessions_since_shock"]=np.where(np.isfinite(scar.sessions_since_shock),np.log1p(scar.sessions_since_shock),np.nan)
    recent_age=int(g.get("scar_recent_max_age",504))
    scar["recent_post_shock"]=(scar.sessions_since_shock<=recent_age).astype(int)
    scar.to_parquet(out/"scar_fragility_dataset.parquet",index=False)

    # PRIMARY H5 follows the scientific definition: structural deformation while observed
    # stress is back to normal, after at least one detected shock. There is deliberately
    # no arbitrary one-year age cutoff. Shock recency is included in BOTH M0 and M1.
    h5_sample=scar[(scar.stress_normalized==1)&(scar.has_prior_shock==1)].copy()
    h5_recent=h5_sample[h5_sample.recent_post_shock==1].copy()
    h5_sample.to_parquet(out/"H5_primary_sample.parquet",index=False)
    h5_recent.to_parquet(out/"H5_recent504_sample.parquet",index=False)
    co=h5_sample["future_coextreme"].dropna() if "future_coextreme" in h5_sample else pd.Series(dtype=float)
    h5diag={
        "rolling_rows":int(len(scar)),
        "normal_stress_rows":int((scar.stress_normalized==1).sum()),
        "after_first_shock_rows":int((scar.has_prior_shock==1).sum()),
        "primary_eligible_rows":int(len(h5_sample)),
        "recent_eligible_rows":int(len(h5_recent)),
        "recent_max_age_sessions":recent_age,
        "primary_definition":"stress_normalized == 1 AND has_prior_shock == 1; no hard shock-age cutoff",
        "common_recency_control":"log(1 + sessions_since_shock) included in M0 and M1",
        "fragility_horizon_sessions":int(g["fragility_horizon"]),
        "rolling_step_sessions":int(g["rolling_step"]),
        "target_nonmissing":{t:int(h5_sample[t].notna().sum()) for t in ("future_avg_corr","future_lambda1_share","future_coextreme")},
        "coextreme_positive_n":int(co.sum()) if len(co) else 0,
        "coextreme_negative_n":int((co==0).sum()) if len(co) else 0,
        "unique_shock_episodes":int(h5_sample.loc[h5_sample.last_shock_id!="","last_shock_id"].nunique()) if "last_shock_id" in h5_sample else 0,
    }
    _write_json(out/"H5_sample_diagnostics.json",h5diag)
    h5design={
        "primary_target":"future_lambda1_share",
        "primary_sample":h5diag["primary_definition"],
        "common_predictors_M0":["stress","current_avg_corr","current_lambda1_share","market_return_1d","market_return_5d","log_sessions_since_shock"],
        "incremental_predictor_M1":"scar",
        "outcome_horizon":int(g["fragility_horizon"]),
        "test_block":int(g["oos_test_block"]),
        "min_train":int(g["oos_min_train"]),
        "min_oos_predictions":int(g.get("oos_min_predictions",100)),
        "purge":"training target window must end before first test feature date",
        "recent_robustness_max_age_sessions":recent_age,
    }
    _write_json(out/"H5_design_lock.json",h5design)
    logger.info("[%s] H5 sample | primary eligible=%d | recent<=%d=%d | lambda1 target=%d | coextreme +/-%d/%d",market.upper(),h5diag["primary_eligible_rows"],recent_age,h5diag["recent_eligible_rows"],h5diag["target_nonmissing"]["future_lambda1_share"],h5diag["coextreme_positive_n"],h5diag["coextreme_negative_n"])
    logger.info("[%s] stage 8/9: purged walk-forward H5 tests",market.upper())

    def _run_h5(sample):
        ans={}
        for target in ("future_avg_corr","future_lambda1_share"):
            ans[target]=purged_walk_forward_incremental(
                sample,target,int(g["fragility_horizon"]),test_block=int(g["oos_test_block"]),
                min_train=int(g["oos_min_train"]),alpha=float(g["oos_ridge_alpha"]),
                min_oos=int(g.get("oos_min_predictions",100)),bootstrap_reps=int(g.get("oos_bootstrap_reps",1000)),
            )
        ans["future_coextreme"]=purged_walk_forward_coextreme(
            sample,int(g["fragility_horizon"]),test_block=int(g["oos_test_block"]),
            min_train=int(g["oos_min_train_classification"]),C=float(g["oos_logit_C"]),
            min_oos=int(g.get("oos_min_class_predictions",100)),min_class_train=int(g.get("oos_min_class_train",5)),
            min_class_oos=int(g.get("oos_min_class_oos",5)),bootstrap_reps=int(g.get("oos_bootstrap_reps",1000)),
        )
        return ans

    h5=_run_h5(h5_sample)
    h5_recent_results=_run_h5(h5_recent) if len(h5_recent) else {"error":"no recent sample"}
    _write_json(out/"H5_OOS_fragility.json",h5)
    _write_json(out/"H5_OOS_fragility_recent504.json",h5_recent_results)
    if bool(g.get("make_plots",True)):
        logger.info("[%s] stage 9/9: generating figures",market.upper())
        make_all_figures(out,rg,horizons,pathdf,sumdf,scar)
    else:
        logger.info("[%s] stage 9/9: figures disabled",market.upper())

    alpha_test=float(g.get("confirmatory_alpha",0.05))
    h5p=h5.get("future_lambda1_share",{})
    decisions={
        "role":mc["role"],"alpha":alpha_test,
        "H3_shock_geometry_pass":bool(np.isfinite(h3.get("median_shock_minus_pre_D",np.nan)) and h3.get("median_shock_minus_pre_D",-np.inf)>0 and np.isfinite(h3.get("wilcoxon_shock_gt_pre_p",np.nan)) and h3.get("wilcoxon_shock_gt_pre_p",1.0)<alpha_test),
        "H4_primary_hysteresis_pass":bool(np.isfinite(h4.get("median_H_mean_gap",np.nan)) and h4.get("median_H_mean_gap",-np.inf)>0 and np.isfinite(h4.get("wilcoxon_H_greater_p",np.nan)) and h4.get("wilcoxon_H_greater_p",1.0)<alpha_test),
        "H4_secondary_tau_pass":bool(
            np.isfinite(h4.get("median_tau_gap_lower_bound_sessions",np.nan))
            and h4.get("median_tau_gap_lower_bound_sessions",-np.inf)>0
            and np.isfinite(h4.get("fraction_tauB_gt_tauV_identified",np.nan))
            and h4.get("fraction_tauB_gt_tauV_identified",0.0)>0.5
            and np.isfinite(h4.get("sign_tau_gap_greater_p",np.nan))
            and h4.get("sign_tau_gap_greater_p",1.0)<alpha_test
        ),
        "H5_primary_lambda1_OOS_pass":bool(np.isfinite(h5p.get("delta_MSE_M0_minus_M1",np.nan)) and h5p.get("delta_MSE_M0_minus_M1",-np.inf)>0 and np.isfinite(h5p.get("delta_MSE_p_one_sided",np.nan)) and h5p.get("delta_MSE_p_one_sided",1.0)<alpha_test),
    }
    _write_json(out/"endpoint_decisions.json",decisions)

    summary={"market":market.upper(),"role":mc["role"],"benchmark":benchmark,"n_assets":len(assets),"n_event_core_assets":len(event_assets),"n_events":len(events),"ridge_alpha":alphas,"event_ridge_alpha":event_alphas,"H1":h1,"H2":h2,"H3":h3,"H4":h4,"H5":h5,"decisions":decisions,"backend":runtime_backend}
    _write_json(out/"summary.json",summary)
    logger.info("[%s] complete | assets=%d | events=%d | backend=%s",market.upper(),len(assets),len(events),runtime_backend["selected_compute_backend"])
    return summary
