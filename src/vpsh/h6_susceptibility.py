from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from .operators import fit_geometry_block
from .runtime import get_logger, progress


@dataclass
class H6Run:
    market: str
    run_dir: Path
    z: pd.DataFrame
    stress: pd.DataFrame
    paths: pd.DataFrame
    summaries: pd.DataFrame
    event_assets: list[str]
    ridge_alpha: dict[int, float]
    horizons: list[int]
    block_size: int
    baseline_blocks: int
    min_rows: int
    prefer_cuda: bool


@dataclass
class EventMatrices:
    baseline: np.ndarray
    shock: np.ndarray
    global_sign: float = 1.0


def _jsonable(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, pd.Timestamp): return x.isoformat()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_jsonable(v) for v in x]
    return x


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2, allow_nan=True), encoding="utf-8")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_mean(mats: list[np.ndarray]) -> np.ndarray:
    if not mats:
        raise ValueError("no baseline matrices")
    ref = np.asarray(mats[0], dtype=np.float64)
    acc = np.zeros_like(ref)
    for B in mats:
        X = np.asarray(B, dtype=np.float64)
        if float(np.vdot(X, ref)) < 0:
            X = -X
        acc += X
    n = float(np.linalg.norm(acc))
    if n <= 1e-12:
        raise ValueError("degenerate baseline geometry")
    return (acc / n).astype(np.float32)


def _align(B: np.ndarray, ref: np.ndarray) -> np.ndarray:
    X = np.asarray(B, dtype=np.float32)
    return -X if float(np.vdot(X, ref)) < 0 else X


def _pos(idx: pd.DatetimeIndex, date, side: str = "nearest") -> int:
    t = pd.Timestamp(date)
    if side == "left":
        return int(idx.searchsorted(t, side="left"))
    if side == "right":
        return int(idx.searchsorted(t, side="right"))
    return int(idx.get_indexer([t], method="nearest")[0])


def _block_bounds(idx: pd.DatetimeIndex, row: pd.Series) -> tuple[int, int]:
    s = _pos(idx, row["start"], "left")
    e = _pos(idx, row["end"], "right")
    return s, e


def _normal_mask(stress: pd.DataFrame) -> np.ndarray:
    S = stress["stress"].to_numpy(float)
    N = stress["normal_threshold"].to_numpy(float)
    return np.isfinite(S) & np.isfinite(N) & (S <= N)


def _first_sustained_true(mask: np.ndarray, start: int, stop: int, consecutive: int) -> int | None:
    run = 0
    for i in range(max(0, start), min(len(mask), stop)):
        if bool(mask[i]):
            run += 1
        else:
            run = 0
        if run >= consecutive:
            return i - consecutive + 1
    return None


def _window_normal_fraction(mask: np.ndarray, s: int, e: int) -> float:
    if s < 0 or e > len(mask) or e <= s:
        return np.nan
    x = mask[s:e]
    return float(np.mean(x)) if len(x) else np.nan


def _first_clean_recovery_block(
    normal_mask: np.ndarray,
    recovery_start: int,
    latest_end_exclusive: int,
    block_size: int,
    min_normal_fraction: float,
    step: int,
) -> tuple[int, int, float] | None:
    latest_start = latest_end_exclusive - block_size
    if latest_start < recovery_start:
        return None
    for s in range(recovery_start, latest_start + 1, max(1, step)):
        e = s + block_size
        frac = _window_normal_fraction(normal_mask, s, e)
        if np.isfinite(frac) and frac >= min_normal_fraction:
            return s, e, frac
    return None


def _causal_trailing_state_block(
    recovery_confirm_pos: int,
    next_shock_start: int,
    block_size: int,
) -> tuple[int, int] | None:
    """Causal operator state ending on the date recovery is confirmed.

    The block may intentionally contain shock-period observations: that is the
    structural memory H6 is trying to measure.  No future normal-stress data
    are required.
    """
    e = int(recovery_confirm_pos) + 1
    s = e - int(block_size)
    if s < 0 or e > int(next_shock_start) or e <= s:
        return None
    return s, e


def _last_clean_pre_next_block(
    normal_mask: np.ndarray,
    earliest_start: int,
    latest_end_exclusive: int,
    block_size: int,
    min_normal_fraction: float,
    step: int,
) -> tuple[int, int, float] | None:
    latest_start = latest_end_exclusive - block_size
    if latest_start < earliest_start:
        return None
    for s in range(latest_start, earliest_start - 1, -max(1, step)):
        e = s + block_size
        frac = _window_normal_fraction(normal_mask, s, e)
        if np.isfinite(frac) and frac >= min_normal_fraction:
            return s, e, frac
    return None


def _load_run(run_dir: str | Path, research_cfg: dict, h6_cfg: dict) -> H6Run:
    run_dir = Path(run_dir)
    required = [
        "summary.json", "event_block_paths.parquet", "event_summaries.csv",
        "z_idiosyncratic_logvol.parquet", "market_stress.parquet",
        "event_core_assets.csv", "event_ridge_alpha.json",
    ]
    missing = [x for x in required if not (run_dir / x).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing H6 inputs: {missing}")

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8-sig"))
    market = str(summary["market"]).upper()
    z = pd.read_parquet(run_dir / "z_idiosyncratic_logvol.parquet")
    z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(pd.to_datetime(z.index), "tz", None) is not None else pd.to_datetime(z.index)
    stress = pd.read_parquet(run_dir / "market_stress.parquet")
    stress.index = pd.to_datetime(stress.index).tz_localize(None) if getattr(pd.to_datetime(stress.index), "tz", None) is not None else pd.to_datetime(stress.index)
    stress = stress.reindex(z.index)
    paths = pd.read_parquet(run_dir / "event_block_paths.parquet")
    for c in ("start", "end", "center"):
        if c in paths.columns:
            paths[c] = pd.to_datetime(paths[c]).dt.tz_localize(None) if getattr(pd.to_datetime(paths[c]).dt, "tz", None) is not None else pd.to_datetime(paths[c])
    summaries = pd.read_csv(run_dir / "event_summaries.csv")
    if "peak_date" in summaries:
        summaries["peak_date"] = pd.to_datetime(summaries["peak_date"]).dt.tz_localize(None)
    event_assets = pd.read_csv(run_dir / "event_core_assets.csv")["ticker"].astype(str).tolist()
    z = z.reindex(columns=event_assets)
    ridge_raw = json.loads((run_dir / "event_ridge_alpha.json").read_text(encoding="utf-8-sig"))
    ridge_alpha = {int(k): float(v) for k, v in ridge_raw.items()}
    g = research_cfg["global"]
    horizons = [int(h) for h in g.get("event_horizons", sorted(ridge_alpha))]
    return H6Run(
        market=market, run_dir=run_dir, z=z, stress=stress, paths=paths, summaries=summaries,
        event_assets=event_assets, ridge_alpha=ridge_alpha, horizons=horizons,
        block_size=int(h6_cfg.get("scar_block_size", g.get("event_block_size", 84))),
        baseline_blocks=int(h6_cfg.get("baseline_blocks", g.get("event_baseline_blocks", 2))),
        min_rows=int(h6_cfg.get("event_block_min_rows", g.get("event_block_min_rows", 55))),
        prefer_cuda=bool(g.get("prefer_cuda", True)),
    )


def _valid_event_ids(run: H6Run) -> list[str]:
    pids = set(run.paths["event_id"].astype(str))
    s = run.summaries.copy()
    if "H_mean_gap" in s:
        s = s[np.isfinite(pd.to_numeric(s["H_mean_gap"], errors="coerce"))]
    ids = [str(x) for x in s["event_id"] if str(x) in pids]
    # Chronological order by peak date from event summaries.
    peak = {str(r.event_id): pd.Timestamp(r.peak_date) for r in s.itertuples()}
    return sorted(ids, key=lambda x: peak[x])


def _event_row(run: H6Run, event_id: str) -> pd.Series:
    z = run.summaries[run.summaries.event_id.astype(str) == str(event_id)]
    if len(z) != 1:
        raise ValueError(f"{run.market} {event_id}: expected one event summary row, found {len(z)}")
    return z.iloc[0]


def _event_paths(run: H6Run, event_id: str) -> pd.DataFrame:
    q = run.paths[run.paths.event_id.astype(str) == str(event_id)].copy()
    if len(q) == 0:
        raise ValueError(f"{run.market} {event_id}: no path rows")
    return q.sort_values("center_pos" if "center_pos" in q else "center")


def _fit_B(run: H6Run, s: int, e: int) -> np.ndarray:
    fit = fit_geometry_block(
        run.z.to_numpy(np.float32), s, e, run.horizons, run.ridge_alpha,
        min_rows=run.min_rows, prefer_cuda=run.prefer_cuda,
    )
    return np.asarray(fit.B, dtype=np.float32)


def _build_event_matrices(run: H6Run, event_ids: list[str]) -> dict[str, EventMatrices]:
    out: dict[str, EventMatrices] = {}
    for eid in progress(event_ids, total=len(event_ids), desc=f"H6 {run.market} event matrices", unit="event"):
        p = _event_paths(run, eid)
        pre = p[p.phase.astype(str) == "pre"].sort_values("center_pos" if "center_pos" in p else "center")
        shock = p[p.phase.astype(str) == "shock"]
        if len(pre) < run.baseline_blocks or len(shock) != 1:
            raise ValueError(f"{run.market} {eid}: incomplete pre/shock path")
        base_mats = []
        for _, r in pre.iloc[:run.baseline_blocks].iterrows():
            s, e = _block_bounds(run.z.index, r)
            base_mats.append(_fit_B(run, s, e))
        B0 = _normalize_mean(base_mats)
        ss, ee = _block_bounds(run.z.index, shock.iloc[0])
        Bs = _align(_fit_B(run, ss, ee), B0)
        out[eid] = EventMatrices(baseline=B0, shock=Bs, global_sign=1.0)

    # Fix the factorization sign indeterminacy across events within the same market.
    if out:
        ref = out[event_ids[0]].baseline.copy()
        for eid in event_ids:
            st = out[eid]
            if float(np.vdot(st.baseline, ref)) < 0:
                st.baseline = -st.baseline
                st.shock = -st.shock
                st.global_sign = -1.0
    return out


def _stress_amplitude(row: pd.Series) -> float:
    peak = float(row.get("peak_stress", np.nan))
    base = float(row.get("baseline_stress", np.nan))
    return float(peak - base) if np.isfinite(peak) and np.isfinite(base) else np.nan


def _event_pre_geometry_scale(run: H6Run, event_id: str) -> float:
    p = _event_paths(run, event_id)
    x = pd.to_numeric(p.loc[p.phase.astype(str) == "pre", "D_B"], errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def _pair_rows_for_run(run: H6Run, h6_cfg: dict) -> tuple[list[dict], list[dict], dict[str, EventMatrices], dict[str, np.ndarray]]:
    ids = _valid_event_ids(run)
    mats = _build_event_matrices(run, ids)
    normal = _normal_mask(run.stress)
    consecutive = int(h6_cfg.get("recovery_normal_consecutive", 5))
    min_frac = float(h6_cfg.get("scar_normal_fraction_min", 0.80))
    step = int(h6_cfg.get("scar_scan_step", 1))
    rows: list[dict] = []
    exclusions: list[dict] = []
    vector_cache: dict[str, np.ndarray] = {}

    for j in progress(range(len(ids) - 1), total=max(0, len(ids)-1), desc=f"H6 {run.market} consecutive pairs", unit="pair"):
        prev_id, next_id = ids[j], ids[j + 1]
        prev_row, next_row = _event_row(run, prev_id), _event_row(run, next_id)
        prev_path, next_path = _event_paths(run, prev_id), _event_paths(run, next_id)
        prev_shock = prev_path[prev_path.phase.astype(str) == "shock"].iloc[0]
        next_shock = next_path[next_path.phase.astype(str) == "shock"].iloc[0]
        prev_peak = _pos(run.z.index, prev_row["peak_date"])
        next_peak = _pos(run.z.index, next_row["peak_date"])
        _, prev_shock_end = _block_bounds(run.z.index, prev_shock)
        next_shock_start, _ = _block_bounds(run.z.index, next_shock)

        recovery = _first_sustained_true(normal, max(prev_peak + 1, prev_shock_end), next_shock_start, consecutive)
        if recovery is None:
            exclusions.append({"market": run.market, "previous_event": prev_id, "next_event": next_id, "reason": "no sustained normal-stress recovery before next shock"})
            continue

        # V2 PRIMARY STATE: the first date on which recovery is *known* is the
        # final day of the sustained-normal run.  Estimate B causally from the
        # trailing event-sized window ending on that date.  Requiring 84 future
        # calm sessions would condition on post-recovery information and was
        # the source of the V1 feasibility collapse (7 eligible pairs).
        recovery_confirm = recovery + consecutive - 1
        rec_bounds = _causal_trailing_state_block(recovery_confirm, next_shock_start, run.block_size)
        if rec_bounds is None:
            exclusions.append({"market": run.market, "previous_event": prev_id, "next_event": next_id, "reason": "insufficient causal history for recovery-state operator before next shock"})
            continue
        rs, re = rec_bounds
        rfrac = _window_normal_fraction(normal, rs, re)  # descriptive only; never an eligibility filter

        # SECONDARY state immediately before the next shock.  Keep the original
        # clean-normal definition; its missingness cannot remove a primary pair.
        late_block = _last_clean_pre_next_block(normal, recovery_confirm, next_shock_start, run.block_size, min_frac, step)
        if late_block is None:
            ls = le = None
            lfrac = np.nan
        else:
            ls, le, lfrac = late_block

        try:
            # Fit sign is arbitrary; align directly to the already globally
            # signed event-k baseline.
            Brec = _align(_fit_B(run, rs, re), mats[prev_id].baseline)
            Blate = _align(_fit_B(run, ls, le), mats[prev_id].baseline) if ls is not None else None
        except Exception as exc:
            exclusions.append({"market": run.market, "previous_event": prev_id, "next_event": next_id, "reason": f"operator fit failed: {exc}"})
            continue

        Erec = np.asarray(Brec - mats[prev_id].baseline, dtype=np.float32)
        Elate = np.asarray(Blate - mats[prev_id].baseline, dtype=np.float32) if Blate is not None else None
        Enext = np.asarray(mats[next_id].shock - mats[next_id].baseline, dtype=np.float32)
        Crec = float(np.linalg.norm(Erec))
        Clate = float(np.linalg.norm(Elate)) if Elate is not None else np.nan
        Dnext = float(np.linalg.norm(Enext))
        dS_next = _stress_amplitude(next_row)
        dS_prev = _stress_amplitude(prev_row)
        if not (np.isfinite(Crec) and np.isfinite(Dnext) and np.isfinite(dS_next) and dS_next > 0):
            exclusions.append({"market": run.market, "previous_event": prev_id, "next_event": next_id, "reason": "non-finite primary H6 variable or non-positive next shock amplitude"})
            continue

        rec_center = (rs + re - 1) // 2
        late_center = (ls + le - 1) // 2 if ls is not None else None
        age = int(next_peak - rec_center)
        age_late = int(next_peak - late_center) if late_center is not None else np.nan
        pre_scale = _event_pre_geometry_scale(run, prev_id)
        denom = float(np.linalg.norm(Erec) * np.linalg.norm(Enext))
        cosF = float(np.vdot(Erec, Enext) / denom) if denom > 1e-12 else np.nan
        denom_late = float(np.linalg.norm(Elate) * np.linalg.norm(Enext)) if Elate is not None else np.nan
        cosF_late = float(np.vdot(Elate, Enext) / denom_late) if np.isfinite(denom_late) and denom_late > 1e-12 else np.nan

        pair_key = f"{run.market}:{prev_id}->{next_id}"
        vector_cache[pair_key + ":scar_recovery"] = Erec
        if Elate is not None:
            vector_cache[pair_key + ":scar_pre_next"] = Elate
        vector_cache[pair_key + ":next_shock"] = Enext
        rows.append({
            "market": run.market,
            "previous_event": prev_id,
            "next_event": next_id,
            "previous_peak_date": pd.Timestamp(prev_row["peak_date"]),
            "next_peak_date": pd.Timestamp(next_row["peak_date"]),
            "recovery_confirm_date": run.z.index[recovery_confirm],
            "recovery_state_definition": "causal_trailing_84_at_sustained_normal_confirmation",
            "recovery_block_start": run.z.index[rs],
            "recovery_block_end": run.z.index[re-1],
            "recovery_normal_fraction": rfrac,
            "pre_next_block_start": run.z.index[ls] if ls is not None else pd.NaT,
            "pre_next_block_end": run.z.index[le-1] if le is not None else pd.NaT,
            "pre_next_normal_fraction": lfrac,
            "C_recovery": Crec,
            "C_pre_next": Clate,
            "D_shock_next": Dnext,
            "deltaS_next": dS_next,
            "deltaS_previous": dS_prev,
            "sessions_recovery_to_next_peak": age,
            "sessions_pre_next_to_next_peak": age_late,
            "log1p_sessions_recovery_to_next_peak": float(np.log1p(max(age, 0))),
            "pre_geometry_scale": pre_scale,
            "chi_next": float(Dnext / dS_next),
            "cosF_recovery_to_next_shock": cosF,
            "cosF_pre_next_to_next_shock": cosF_late,
            "previous_H_mean_gap": float(prev_row.get("H_mean_gap", np.nan)),
            "previous_tau_B_right_censored": bool(prev_row.get("tau_B_right_censored", False)) if pd.notna(prev_row.get("tau_B_right_censored", np.nan)) else False,
        })
    return rows, exclusions, mats, vector_cache


def _control_columns(h6_cfg: dict, tier: str = "primary") -> list[str]:
    if tier == "extended":
        default = ["deltaS_next", "log1p_sessions_recovery_to_next_peak", "deltaS_previous", "pre_geometry_scale"]
        return list(h6_cfg.get("extended_controls", default))
    default = ["deltaS_next", "log1p_sessions_recovery_to_next_peak"]
    return list(h6_cfg.get("primary_controls", default))


def _design_matrix(df: pd.DataFrame, predictor: str, h6_cfg: dict, tier: str = "primary") -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    cols = [predictor] + _control_columns(h6_cfg, tier)
    use = df.dropna(subset=cols + ["D_shock_next", "market"]).copy()
    markets = sorted(use.market.astype(str).unique())
    names = ["intercept"] + cols
    Xparts = [np.ones((len(use), 1), float), use[cols].to_numpy(float)]
    if len(markets) > 1:
        for m in markets[1:]:
            Xparts.append((use.market.astype(str).to_numpy() == m).astype(float)[:, None])
            names.append(f"FE_{m}")
    X = np.column_stack(Xparts)
    y = use["D_shock_next"].to_numpy(float)
    return X, y, names, use


def _ols_hc3(X: np.ndarray, y: np.ndarray) -> dict:
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    Hdiag = np.sum((X @ XtX_inv) * X, axis=1)
    adj = resid / np.maximum(1.0 - Hdiag, 1e-8)
    meat = X.T @ ((adj * adj)[:, None] * X)
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t = beta / np.where(se > 0, se, np.nan)
    df = max(1, n - p)
    p2 = 2.0 * stats.t.sf(np.abs(t), df=df)
    pp = stats.t.sf(t, df=df)
    pn = stats.t.cdf(t, df=df)
    return {"beta": beta, "se_hc3": se, "t_hc3": t, "p_two_sided_hc3": p2, "p_positive_hc3": pp, "p_negative_hc3": pn, "df": df, "n": n, "p": p, "resid": resid, "hat": Hdiag}


def _residualize(v: np.ndarray, X0: np.ndarray) -> np.ndarray:
    return v - X0 @ (np.linalg.pinv(X0) @ v)


def _partial_residuals(df: pd.DataFrame, predictor: str, h6_cfg: dict, tier: str = "primary") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cols0 = _control_columns(h6_cfg, tier)
    use = df.dropna(subset=[predictor, "D_shock_next", "market"] + cols0).copy().sort_values(["market", "next_peak_date"]).reset_index(drop=True)
    markets = sorted(use.market.astype(str).unique())
    X0parts = [np.ones((len(use), 1), float)]
    if cols0:
        X0parts.append(use[cols0].to_numpy(float))
    if len(markets) > 1:
        for m in markets[1:]:
            X0parts.append((use.market.astype(str).to_numpy() == m).astype(float)[:, None])
    X0 = np.column_stack(X0parts)
    yres = _residualize(use.D_shock_next.to_numpy(float), X0)
    cres = _residualize(use[predictor].to_numpy(float), X0)
    return use, yres, cres


def _slope(c: np.ndarray, y: np.ndarray) -> float:
    den = float(np.dot(c, c))
    return float(np.dot(c, y) / den) if den > 1e-15 else np.nan


def _circular_shift_distribution(use: pd.DataFrame, yres: np.ndarray, cres: np.ndarray, max_exact: int = 200000) -> np.ndarray:
    groups = []
    for m in sorted(use.market.astype(str).unique()):
        ix = np.flatnonzero(use.market.astype(str).to_numpy() == m)
        groups.append(ix)
    counts = [len(ix) for ix in groups]
    total = int(np.prod(counts, dtype=np.int64)) if counts else 0
    if total <= 0 or total > max_exact:
        return np.array([], float)
    vals = np.empty(total, float)
    k = 0
    for shifts in itertools.product(*[range(n) for n in counts]):
        cp = cres.copy()
        for ix, sh in zip(groups, shifts):
            cp[ix] = np.roll(cres[ix], sh)
        vals[k] = _slope(cp, yres)
        k += 1
    return vals


def _mc_within_market_permutation(use: pd.DataFrame, yres: np.ndarray, cres: np.ndarray, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(use.market.astype(str).to_numpy() == m) for m in sorted(use.market.astype(str).unique())]
    vals = np.empty(reps, float)
    for b in range(reps):
        cp = cres.copy()
        for ix in groups:
            cp[ix] = cres[rng.permutation(ix)]
        vals[b] = _slope(cp, yres)
    return vals


def _randomization_p(null: np.ndarray, observed: float) -> dict:
    x = np.asarray(null, float)
    x = x[np.isfinite(x)]
    if not len(x) or not np.isfinite(observed):
        return {"n_null": int(len(x)), "p_two_sided": np.nan, "p_positive": np.nan, "p_negative": np.nan}
    # Distribution includes the identity assignment for the exact circular-shift test.
    return {
        "n_null": int(len(x)),
        "p_two_sided": float(np.mean(np.abs(x) >= abs(observed))),
        "p_positive": float(np.mean(x >= observed)),
        "p_negative": float(np.mean(x <= observed)),
        "null_q025": float(np.quantile(x, .025)),
        "null_q50": float(np.quantile(x, .50)),
        "null_q975": float(np.quantile(x, .975)),
    }


def _fit_primary(df: pd.DataFrame, predictor: str, h6_cfg: dict, tier: str = "primary") -> dict:
    X, y, names, use_model = _design_matrix(df, predictor, h6_cfg, tier=tier)
    min_resid_df = int(h6_cfg.get("minimum_residual_df", 5))
    if len(y) - X.shape[1] < min_resid_df:
        raise RuntimeError(
            f"H6 {tier} model underidentified/too fragile: n={len(y)}, p={X.shape[1]}, "
            f"residual_df={len(y)-X.shape[1]} < {min_resid_df}. "
            "Do not lower this guard; inspect H6_pair_exclusions.csv."
        )
    fit = _ols_hc3(X, y)
    j = names.index(predictor)
    use, yres, cres = _partial_residuals(df, predictor, h6_cfg, tier=tier)
    beta_fwl = _slope(cres, yres)
    circ = _circular_shift_distribution(use, yres, cres)
    mc_reps = int(h6_cfg.get("inference", {}).get("monte_carlo_within_market_permutations", 50000))
    mc = _mc_within_market_permutation(use, yres, cres, mc_reps, int(h6_cfg.get("seed", 20260816))) if mc_reps > 0 else np.array([])

    lomo = {}
    for m in sorted(use.market.astype(str).unique()):
        d = use[use.market.astype(str) != m]
        try:
            X2, y2, n2, _ = _design_matrix(d, predictor, h6_cfg, tier=tier)
            if len(y2) <= X2.shape[1] + 1:
                lomo[m] = np.nan
                continue
            b2 = np.linalg.pinv(X2) @ y2
            lomo[m] = float(b2[n2.index(predictor)])
        except Exception:
            lomo[m] = np.nan

    loo_event = []
    events = sorted(set(zip(use.market.astype(str), use.previous_event.astype(str))) | set(zip(use.market.astype(str), use.next_event.astype(str))))
    for m, eid in events:
        d = use[~((use.market.astype(str) == m) & ((use.previous_event.astype(str) == eid) | (use.next_event.astype(str) == eid)))]
        try:
            X2, y2, n2, _ = _design_matrix(d, predictor, h6_cfg, tier=tier)
            if len(y2) <= X2.shape[1] + 1:
                continue
            b2 = np.linalg.pinv(X2) @ y2
            loo_event.append(float(b2[n2.index(predictor)]))
        except Exception:
            pass

    sd_c = float(np.std(use[predictor].to_numpy(float), ddof=1)) if len(use) > 1 else np.nan
    sd_y = float(np.std(use.D_shock_next.to_numpy(float), ddof=1)) if len(use) > 1 else np.nan
    beta = float(fit["beta"][j])
    alpha = float(h6_cfg.get("alpha", 0.05))
    circ_p = _randomization_p(circ, beta_fwl)
    mc_p = _randomization_p(mc, beta_fwl)
    return {
        "predictor": predictor,
        "outcome": "D_shock_next",
        "model_tier": tier,
        "controls": _control_columns(h6_cfg, tier),
        "n_pairs": int(len(use)),
        "markets": sorted(use.market.astype(str).unique().tolist()),
        "coefficient_beta": beta,
        "beta_FWL": float(beta_fwl),
        "beta_standardized": float(beta * sd_c / sd_y) if np.isfinite(sd_c) and np.isfinite(sd_y) and sd_y > 0 else np.nan,
        "se_HC3": float(fit["se_hc3"][j]),
        "t_HC3": float(fit["t_hc3"][j]),
        "p_two_sided_HC3": float(fit["p_two_sided_hc3"][j]),
        "p_positive_HC3": float(fit["p_positive_hc3"][j]),
        "p_negative_HC3": float(fit["p_negative_hc3"][j]),
        "df_resid": int(fit["df"]),
        "exact_circular_shift": circ_p,
        "mc_within_market_permutation": mc_p,
        "leave_one_market_out_beta": lomo,
        "leave_one_event_out_beta_min": float(np.min(loo_event)) if loo_event else np.nan,
        "leave_one_event_out_beta_max": float(np.max(loo_event)) if loo_event else np.nan,
        "leave_one_event_out_fraction_positive": float(np.mean(np.asarray(loo_event) > 0)) if loo_event else np.nan,
        "interpretation": "sensitization" if beta > 0 else ("adaptation_or_resilience" if beta < 0 else "null"),
        "primary_any_effect_supported_exploratory": bool(np.isfinite(circ_p["p_two_sided"]) and circ_p["p_two_sided"] < alpha),
        "secondary_positive_sensitization_supported": bool(beta > 0 and np.isfinite(circ_p["p_positive"]) and circ_p["p_positive"] < alpha),
        "note": "H6 is post-confirmatory exploratory. H5 remains unchanged and NOT SUPPORTED.",
    }


def _directional_test(df: pd.DataFrame, h6_cfg: dict) -> dict:
    use = df.dropna(subset=["cosF_recovery_to_next_shock", "market"]).copy().sort_values(["market", "next_peak_date"]).reset_index(drop=True)
    x = use.cosF_recovery_to_next_shock.to_numpy(float)
    if not len(x):
        return {"n_pairs": 0}
    observed = float(np.mean(x))
    observed_med = float(np.median(x))
    groups = [np.flatnonzero(use.market.astype(str).to_numpy() == m) for m in sorted(use.market.astype(str).unique())]
    counts = [len(ix) for ix in groups]
    total = int(np.prod(counts, dtype=np.int64)) if counts else 0
    # For directional null, circularly shift the already-computed actual-pair cosines is NOT valid.
    # Pairwise matrix reassignments are handled in _directional_from_vectors.
    try:
        sign_p = float(stats.binomtest(int(np.sum(x > 0)), len(x), .5, alternative="greater").pvalue)
    except Exception:
        sign_p = np.nan
    try:
        wil = float(stats.wilcoxon(x, alternative="greater", zero_method="wilcox").pvalue) if len(x) >= 3 else np.nan
    except ValueError:
        wil = np.nan
    return {
        "n_pairs": int(len(x)),
        "mean_cosF": observed,
        "median_cosF": observed_med,
        "fraction_positive": float(np.mean(x > 0)),
        "sign_p_positive": sign_p,
        "wilcoxon_p_positive": wil,
        "circular_shift_combinations_expected": total,
    }


def _directional_from_vectors(df: pd.DataFrame, vectors: dict[str, np.ndarray]) -> dict:
    use = df.copy().sort_values(["market", "next_peak_date"]).reset_index(drop=True)
    good_rows = []
    scars, shocks = [], []
    for _, r in use.iterrows():
        key = f"{r.market}:{r.previous_event}->{r.next_event}"
        a = vectors.get(key + ":scar_recovery")
        b = vectors.get(key + ":next_shock")
        if a is None or b is None:
            continue
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            continue
        good_rows.append(r)
        scars.append(a.reshape(-1).astype(float) / na)
        shocks.append(b.reshape(-1).astype(float) / nb)
    if not good_rows:
        return {"n_pairs": 0}
    use = pd.DataFrame(good_rows).reset_index(drop=True)
    scars = np.stack(scars)
    shocks = np.stack(shocks)
    actual_cos = np.sum(scars * shocks, axis=1)
    observed = float(np.mean(actual_cos))

    groups = [np.flatnonzero(use.market.astype(str).to_numpy() == m) for m in sorted(use.market.astype(str).unique())]
    counts = [len(ix) for ix in groups]
    total = int(np.prod(counts, dtype=np.int64))
    null = np.empty(total, float)
    k = 0
    for shifts in itertools.product(*[range(n) for n in counts]):
        vals = []
        for ix, sh in zip(groups, shifts):
            shifted_scars = np.roll(scars[ix], sh, axis=0)
            vals.extend(np.sum(shifted_scars * shocks[ix], axis=1).tolist())
        null[k] = float(np.mean(vals))
        k += 1
    p = _randomization_p(null, observed)
    return {
        "n_pairs": int(len(use)),
        "mean_cosF_actual_next_shock": observed,
        "median_cosF_actual_next_shock": float(np.median(actual_cos)),
        "fraction_cosF_positive": float(np.mean(actual_cos > 0)),
        "exact_within_market_circular_shift": p,
        "interpretation": "positive directional memory" if observed > 0 else "no positive directional memory",
    }


def _design_lock(research_config: Path, h6_config: Path, runs: list[H6Run], h6_cfg: dict) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "design_status": h6_cfg.get("design_status", "exploratory_post_confirmatory_extension"),
        "question": h6_cfg.get("question"),
        "original_H5_status": "UNCHANGED; NOT SUPPORTED in the existing study",
        "design_revision": "H6-v2 feasibility correction made after V1 stopped before coefficient estimation (V1 had only 7 eligible pairs). No H6 effect estimate was inspected.",
        "primary_estimand": "partial slope beta on C_recovery in D_shock_next ~ C_recovery + deltaS_next + log1p(recovery-to-next-shock sessions) + market fixed effects",
        "primary_null": "beta_C_recovery = 0 (two-sided answer to whether the scar changes susceptibility)",
        "secondary_directional_hypothesis": "beta_C_recovery > 0 indicates sensitization; beta < 0 indicates adaptation/resilience",
        "C_recovery_definition": "Frobenius distance from event-k baseline geometry to a causal trailing operator block ending on the 5th consecutive normal-stress session. The trailing block is allowed to contain the preceding shock because unresolved shock history is the state being measured; no future calm sessions are used.",
        "recovery_state_window": f"causal trailing {int(h6_cfg.get('scar_block_size', 84))}-session operator ending when sustained normality is confirmed",
        "clean_normal_block_secondary_only": f"normal fraction >= {float(h6_cfg.get('scar_normal_fraction_min', .80)):.3f} over {int(h6_cfg.get('scar_block_size', 84))} sessions for C_pre_next only",
        "next_shock_response": "D_shock_next = Frobenius distance of next event's shock geometry from that next event's own pre-shock baseline geometry",
        "directional_secondary": "Frobenius cosine between recovery-scar deformation matrix and next-shock deformation matrix; tested against within-market circular-shift re-pairings",
        "inference": ["parsimonious OLS HC3", "exact within-market circular-shift randomization", "Monte Carlo within-market permutation", "leave-one-market-out", "leave-one-event-out", "secondary extended-control model"],
        "multiplicity_policy": "Only the C_recovery amplitude model is primary. C_pre_next and directional-memory analyses are secondary and cannot rescue a failed primary result.",
        "research_config_sha256": _sha256(research_config),
        "h6_config_sha256": _sha256(h6_config),
        "run_inputs": {
            r.market: {
                "run_dir": str(r.run_dir),
                "summary_sha256": _sha256(r.run_dir / "summary.json"),
                "event_summaries_sha256": _sha256(r.run_dir / "event_summaries.csv"),
                "event_block_paths_sha256": _sha256(r.run_dir / "event_block_paths.parquet"),
                "event_core_assets_sha256": _sha256(r.run_dir / "event_core_assets.csv"),
            } for r in runs
        },
    }


def run_h6(
    research_config: str | Path,
    h6_config: str | Path,
    run_dirs: Iterable[str | Path],
    out_dir: str | Path,
) -> dict:
    research_config = Path(research_config)
    h6_config = Path(h6_config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rcfg = yaml.safe_load(research_config.read_text(encoding="utf-8-sig"))
    hcfg_all = yaml.safe_load(h6_config.read_text(encoding="utf-8-sig"))
    hcfg = hcfg_all.get("h6", hcfg_all)
    runs = [_load_run(p, rcfg, hcfg) for p in run_dirs]
    markets = [r.market for r in runs]
    if len(set(markets)) != len(markets):
        raise ValueError(f"duplicate market run supplied: {markets}")

    # PRE-RESULT lock: write exact design and input hashes before fitting any H6 pair model.
    lock = _design_lock(research_config, h6_config, runs, hcfg)
    _write_json(out / "H6_design_lock.json", lock)

    all_rows, all_excl = [], []
    vector_cache: dict[str, np.ndarray] = {}
    logger = get_logger()
    for run in runs:
        logger.info("[H6:%s] constructing consecutive-shock pairs", run.market)
        rows, excl, _, vec = _pair_rows_for_run(run, hcfg)
        all_rows.extend(rows)
        all_excl.extend(excl)
        vector_cache.update(vec)

    pairs = pd.DataFrame(all_rows)
    excl = pd.DataFrame(all_excl)
    pairs.to_csv(out / "H6_pair_dataset.csv", index=False)
    excl.to_csv(out / "H6_pair_exclusions.csv", index=False)
    if len(pairs) == 0:
        raise RuntimeError("H6 has zero eligible consecutive-shock pairs; inspect H6_pair_exclusions.csv")

    primary = _fit_primary(pairs, "C_recovery", hcfg, tier="primary")
    # Extended controls are a robustness check only; they cannot rescue primary.
    try:
        extended = _fit_primary(pairs, "C_recovery", hcfg, tier="extended")
    except RuntimeError as exc:
        extended = {"status": "not_estimable", "reason": str(exc)}
    if bool(hcfg.get("pre_next_state_secondary", True)):
        try:
            secondary_pre_next = _fit_primary(pairs, "C_pre_next", hcfg, tier="primary")
        except RuntimeError as exc:
            secondary_pre_next = {"status": "not_estimable", "reason": str(exc)}
    else:
        secondary_pre_next = {}
    directional_basic = _directional_test(pairs, hcfg) if bool(hcfg.get("directional_memory_secondary", True)) else {}
    directional = _directional_from_vectors(pairs, vector_cache) if bool(hcfg.get("directional_memory_secondary", True)) else {}
    directional.update({k: v for k, v in directional_basic.items() if k not in directional})

    # Save matrix deformations for audit/reanalysis without refitting operators.
    keys = sorted(vector_cache)
    if keys:
        np.savez_compressed(out / "H6_direction_matrices.npz", keys=np.asarray(keys, dtype=object), matrices=np.stack([vector_cache[k] for k in keys]))

    alpha = float(hcfg.get("alpha", 0.05))
    verdict = {
        "status": "exploratory_post_confirmatory",
        "primary_H6_any_effect": bool(primary.get("primary_any_effect_supported_exploratory", False)),
        "primary_beta_sign": "positive_sensitization" if primary.get("coefficient_beta", 0) > 0 else ("negative_adaptation_or_resilience" if primary.get("coefficient_beta", 0) < 0 else "zero"),
        "secondary_positive_sensitization": bool(primary.get("secondary_positive_sensitization_supported", False)),
        "directional_memory_secondary": bool(
            np.isfinite(directional.get("mean_cosF_actual_next_shock", np.nan))
            and directional.get("mean_cosF_actual_next_shock", -np.inf) > 0
            and directional.get("exact_within_market_circular_shift", {}).get("p_positive", 1.0) < alpha
        ),
        "original_H5": "NOT SUPPORTED; unchanged",
        "publication_rule": "Do not call H6 confirmatory on US/EUROPE/JAPAN because H6 was formulated after inspecting the original study. Freeze this design and use a new market for confirmatory validation.",
    }

    result = {
        "question": hcfg.get("question"),
        "n_pairs": int(len(pairs)),
        "potential_pairs": int(sum(max(0, len(_valid_event_ids(r)) - 1) for r in runs)),
        "pairs_by_market": {str(k): int(v) for k, v in pairs.groupby("market").size().to_dict().items()},
        "n_exclusions": int(len(excl)),
        "exclusion_reason_counts": {str(k): int(v) for k, v in (excl["reason"].value_counts().to_dict().items() if len(excl) and "reason" in excl else [])},
        "primary_amplitude_C_recovery": primary,
        "robustness_extended_controls_C_recovery": extended,
        "secondary_pre_next_state": secondary_pre_next,
        "secondary_directional_memory": directional,
        "verdict": verdict,
    }
    _write_json(out / "H6_primary_amplitude.json", primary)
    _write_json(out / "H6_robustness_extended_controls.json", extended)
    _write_json(out / "H6_secondary_pre_next.json", secondary_pre_next)
    _write_json(out / "H6_directional_memory.json", directional)
    _write_json(out / "H6_summary.json", result)

    report = "# H6 — Hysteretic Shock Susceptibility\n\n"
    report += f"Question: {hcfg.get('question')}\n\n"
    report += f"Eligible consecutive-shock pairs: **{len(pairs)}** ({', '.join(f'{m}={n}' for m,n in result['pairs_by_market'].items())}).\n\n"
    report += f"Primary beta on C_recovery: **{primary.get('coefficient_beta', np.nan):.6g}**; exact circular-shift two-sided p = **{primary.get('exact_circular_shift',{}).get('p_two_sided', np.nan):.6g}**.\n\n"
    report += f"Interpretation: **{primary.get('interpretation','NA')}**. Primary exploratory evidence = **{verdict['primary_H6_any_effect']}**.\n\n"
    report += f"Directional memory mean cosine: **{directional.get('mean_cosF_actual_next_shock', np.nan):.6g}**; circular-shift positive p = **{directional.get('exact_within_market_circular_shift',{}).get('p_positive', np.nan):.6g}**.\n\n"
    report += "Original H5 remains NOT SUPPORTED. H6 is a post-confirmatory exploratory extension and requires a new market for genuine confirmation.\n"
    (out / "H6_report.md").write_text(report, encoding="utf-8")
    logger.info("[H6] complete | pairs=%d | beta=%.6g | circular p2=%.6g", len(pairs), primary.get("coefficient_beta", np.nan), primary.get("exact_circular_shift", {}).get("p_two_sided", np.nan))
    return result


def selftest() -> dict:
    # Regression sanity: positive C effect must be recovered after controls/market FE.
    rng = np.random.default_rng(20260816)
    rows = []
    for market, n, shift in [("US", 8, 0.0), ("EUROPE", 9, .08), ("JAPAN", 9, -.05)]:
        for k in range(n):
            C = rng.normal()
            ds = 1.0 + .2 * rng.normal()
            age = 100 + 20 * k
            prev = 1.0 + .2 * rng.normal()
            pre = .3 + .05 * rng.normal()
            y = .4 + .35*C + .25*ds + .04*np.log1p(age) + .05*prev + .08*pre + shift + .05*rng.normal()
            rows.append({"market":market,"previous_event":f"E{k}","next_event":f"E{k+1}","next_peak_date":pd.Timestamp("2020-01-01")+pd.Timedelta(days=100*k),"C_recovery":C,"C_pre_next":C+.03*rng.normal(),"D_shock_next":y,"deltaS_next":ds,"deltaS_previous":prev,"log1p_sessions_recovery_to_next_peak":np.log1p(age),"pre_geometry_scale":pre,"cosF_recovery_to_next_shock":.2+.05*rng.normal()})
    df = pd.DataFrame(rows)
    cfg = {"alpha":.05,"seed":20260816,"inference":{"monte_carlo_within_market_permutations":2000}}
    fit = _fit_primary(df, "C_recovery", cfg, tier="primary")
    ok = bool(fit["coefficient_beta"] > .2 and fit["exact_circular_shift"]["p_positive"] < .05)
    return {"pass":ok,"beta":fit["coefficient_beta"],"p_positive_circular":fit["exact_circular_shift"]["p_positive"],"n":fit["n_pairs"]}
