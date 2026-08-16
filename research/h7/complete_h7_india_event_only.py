from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from vpsh.hysteresis import detect_events, analyze_event_blocks, aggregate_h4
from vpsh.native import backend_info


MARKET = "INDIA"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(x):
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


def write_json(path: Path, obj) -> None:
    path.write_text(
        json.dumps(jsonable(obj), indent=2, allow_nan=True),
        encoding="utf-8",
    )


def norm_index(idx) -> pd.DatetimeIndex:
    x = pd.DatetimeIndex(pd.to_datetime(idx))
    if x.tz is not None:
        x = x.tz_localize(None)
    return x


def market_cfg(cfg: dict, market: str) -> dict:
    markets = cfg.get("markets", {})
    if market in markets:
        return markets[market]
    for k, v in markets.items():
        if str(k).upper() == market:
            return v
    raise KeyError(f"{market}: missing market config")


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Audited H7 event-only technical completion for INDIA when the full VPSH "
            "pipeline cannot construct a global pre-study B* because no valid rolling "
            "operator exists before the locked H7 study window."
        )
    )
    ap.add_argument("--config", default="config/research_h7_refractory.yaml")
    ap.add_argument("--run-dir", default="runs/h7_refractory_markets/india")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    run = Path(args.run_dir)

    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    if not run.exists():
        raise FileNotFoundError(run)

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8-sig"))
    g = cfg["global"]
    mc = market_cfg(cfg, MARKET)

    # This helper is deliberately narrow: only the observed INDIA failure mode.
    if (run / "summary.json").exists():
        raise RuntimeError(
            "INDIA already has summary.json; refusing event-only technical completion."
        )

    required = [
        "z_idiosyncratic_logvol.parquet",
        "market_stress.parquet",
        "event_core_assets.csv",
        "event_ridge_alpha.json",
        "ridge_alpha.json",
        "selected_assets.csv",
        "study_manifest.json",
        "backend.json",
        "rolling/rolling_geometry.parquet",
    ]
    missing = [x for x in required if not (run / x).exists()]
    if missing:
        raise FileNotFoundError(f"INDIA technical completion missing inputs: {missing}")

    # Refuse to overwrite partial stage-6 outputs.
    preexisting = [
        x for x in ("events.json", "event_block_paths.parquet", "event_summaries.csv")
        if (run / x).exists()
    ]
    if preexisting:
        raise RuntimeError(
            "Refusing to overwrite pre-existing event outputs: " + ", ".join(preexisting)
        )

    study_start = pd.Timestamp(mc["study_start"])
    study_end = pd.Timestamp(g["study_end"]) if g.get("study_end") else None

    rg = pd.read_parquet(run / "rolling/rolling_geometry.parquet")
    if "date" not in rg.columns:
        raise KeyError("rolling_geometry.parquet has no date column")
    rg_dates = norm_index(rg["date"])
    pre_rows = np.flatnonzero(rg_dates < study_start)

    # Core scientific guard: this helper is allowed only because the full pipeline
    # has ZERO valid pre-study rolling operators, exactly the failure at B*.
    if len(pre_rows) != 0:
        raise RuntimeError(
            f"Refusing event-only completion: found {len(pre_rows)} pre-study rolling "
            "operators, so the observed 'no rows for baseline geometry' condition is absent."
        )

    first_valid = pd.Timestamp(rg_dates.min())
    last_valid = pd.Timestamp(rg_dates.max())
    if first_valid < study_start:
        raise RuntimeError("Unexpected rolling-date state; refusing technical completion.")

    z = pd.read_parquet(run / "z_idiosyncratic_logvol.parquet")
    z.index = norm_index(z.index)

    stress = pd.read_parquet(run / "market_stress.parquet")
    stress.index = norm_index(stress.index)
    stress = stress.reindex(z.index)

    event_assets = (
        pd.read_csv(run / "event_core_assets.csv")["ticker"].astype(str).tolist()
    )
    z_event = z.reindex(columns=event_assets)

    event_alpha_raw = json.loads(
        (run / "event_ridge_alpha.json").read_text(encoding="utf-8-sig")
    )
    event_alphas = {int(k): float(v) for k, v in event_alpha_raw.items()}
    event_horizons = [int(h) for h in g.get("event_horizons", sorted(event_alphas))]

    # Exact stage-6 event detection rule from vpsh.pipeline.
    events = [
        e
        for e in detect_events(
            stress,
            refractory=int(g["event_refractory"]),
            min_pre=int(g["event_min_pre"]),
            min_post=int(g["event_min_post"]),
        )
        if e.peak_date >= study_start
    ]
    if study_end is not None:
        events = [e for e in events if e.peak_date <= study_end]

    write_json(run / "events.json", [e.__dict__ for e in events])

    paths = []
    sums = []
    for e in events:
        try:
            p, s = analyze_event_blocks(
                z_event,
                stress,
                e,
                event_horizons,
                event_alphas,
                block_size=int(g["event_block_size"]),
                n_pre=int(g["event_n_pre"]),
                n_post=int(g["event_n_post"]),
                baseline_blocks=int(g["event_baseline_blocks"]),
                min_rows=int(g["event_block_min_rows"]),
                prefer_cuda=bool(g.get("prefer_cuda", True)),
            )
            paths.append(p)
            sums.append(s)
        except ValueError as exc:
            sums.append(
                {
                    "event_id": e.event_id,
                    "peak_date": e.peak_date,
                    "peak_stress": e.peak_stress,
                    "error": str(exc),
                }
            )

    pathdf = pd.concat(paths, ignore_index=True) if paths else pd.DataFrame()
    sumdf = pd.DataFrame(sums)

    # H7's blinded collector requires this artifact. If there are no valid paths,
    # INDIA is objectively unusable and should be excluded rather than fabricated.
    if pathdf.empty:
        raise RuntimeError(
            "INDIA event-only completion found zero valid event block paths. "
            "Do not fabricate a baseline; exclude INDIA with this objective evidence."
        )

    pathdf.to_parquet(run / "event_block_paths.parquet", index=False)
    sumdf.to_csv(run / "event_summaries.csv", index=False)

    valid = (
        sumdf[
            ~sumdf.get(
                "H_mean_gap",
                pd.Series(index=sumdf.index, dtype=float),
            ).isna()
        ].copy()
        if len(sumdf)
        else pd.DataFrame()
    )

    h4 = aggregate_h4(valid) if len(valid) else {"n_events": 0}

    # Exact pipeline H3 summary, retained only for run audit.
    h3 = {
        "n_events": 0,
        "median_D_shock": np.nan,
        "median_shock_minus_pre_D": np.nan,
        "wilcoxon_shock_gt_pre_p": np.nan,
    }
    if len(pathdf):
        dshock = pathdf[pathdf.phase == "shock"].set_index("event_id").D_B
        dpre = pathdf[pathdf.phase == "pre"].groupby("event_id").D_B.median()
        common = dshock.index.intersection(dpre.index)
        delta = (dshock.loc[common] - dpre.loc[common]).to_numpy(float)
        h3 = {
            "n_events": int(len(delta)),
            "median_D_shock": (
                float(np.median(dshock.loc[common])) if len(delta) else np.nan
            ),
            "median_shock_minus_pre_D": (
                float(np.median(delta)) if len(delta) else np.nan
            ),
            "wilcoxon_shock_gt_pre_p": np.nan,
        }
        if len(delta) >= 3:
            try:
                h3["wilcoxon_shock_gt_pre_p"] = float(
                    stats.wilcoxon(delta, alternative="greater").pvalue
                )
            except ValueError:
                pass

    write_json(run / "H3_shock_deformation.json", h3)
    write_json(run / "H4_structural_hysteresis.json", h4)

    selected_assets = pd.read_csv(run / "selected_assets.csv")
    ridge_alpha = json.loads((run / "ridge_alpha.json").read_text(encoding="utf-8-sig"))
    backend = json.loads((run / "backend.json").read_text(encoding="utf-8-sig"))

    not_estimable = {
        "status": "NOT_ESTIMABLE_IN_H7_EVENT_ONLY_TECHNICAL_COMPLETION",
        "reason": (
            "No valid causal rolling propagation operator exists before the locked "
            f"H7 study_start={study_start.date()}, so a global pre-study B* cannot "
            "be constructed without changing the frozen design."
        ),
    }

    # summary.json is required by the blinded collection engine. Be explicit that
    # this is NOT a full H1-H5 market completion; only H7-required event artifacts
    # are certified.
    summary = {
        "market": MARKET,
        "role": mc["role"],
        "benchmark": mc["benchmark"],
        "n_assets": int(len(selected_assets)),
        "n_event_core_assets": int(len(event_assets)),
        "n_events": int(len(events)),
        "ridge_alpha": ridge_alpha,
        "event_ridge_alpha": event_alpha_raw,
        "H1": not_estimable,
        "H2": not_estimable,
        "H3": h3,
        "H4": h4,
        "H5": not_estimable,
        "decisions": {
            "role": mc["role"],
            "H3_shock_geometry_pass": None,
            "H4_primary_hysteresis_pass": None,
            "H4_secondary_tau_pass": None,
            "H5_primary_lambda1_OOS_pass": None,
            "note": (
                "Endpoint decisions intentionally not promoted in event-only completion; "
                "this artifact exists solely to feed the locked blinded H7 pair collector."
            ),
        },
        "backend": backend,
        "technical_completion": {
            "mode": "H7_EVENT_ONLY_NO_GLOBAL_BSTAR",
            "scientific_design_changed": False,
            "H7_pair_definition_changed": False,
            "H7_inference_computed": False,
            "H7_result_observed": False,
            "global_Bstar_imputed": False,
            "pre_study_rolling_operator_rows": int(len(pre_rows)),
            "rolling_first_valid": str(first_valid.date()),
            "rolling_last_valid": str(last_valid.date()),
            "study_start": str(study_start.date()),
            "study_end": str(study_end.date()) if study_end is not None else None,
        },
    }
    write_json(run / "summary.json", summary)

    input_names = [
        "z_idiosyncratic_logvol.parquet",
        "market_stress.parquet",
        "event_core_assets.csv",
        "event_ridge_alpha.json",
        "ridge_alpha.json",
        "selected_assets.csv",
        "study_manifest.json",
        "backend.json",
        "rolling/rolling_geometry.parquet",
    ]
    output_names = [
        "events.json",
        "event_block_paths.parquet",
        "event_summaries.csv",
        "H3_shock_deformation.json",
        "H4_structural_hysteresis.json",
        "summary.json",
    ]
    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "market": MARKET,
        "purpose": "H7 blinded event-artifact technical completion only",
        "trigger": "ValueError: no rows for baseline geometry",
        "scientific_design_changed": False,
        "H7_pair_definition_changed": False,
        "H7_inference_computed": False,
        "global_Bstar_imputed": False,
        "pre_study_rolling_operator_rows": int(len(pre_rows)),
        "rolling_first_valid": str(first_valid.date()),
        "rolling_last_valid": str(last_valid.date()),
        "events_detected": int(len(events)),
        "valid_event_summaries": int(len(valid)),
        "input_sha256": {
            name: sha256_file(run / name) for name in input_names
        },
        "output_sha256": {
            name: sha256_file(run / name) for name in output_names
        },
        "next": (
            "Run the normal blinded H7 collect command on this INDIA run directory. "
            "Do not rerun full vpsh run for INDIA and do not inspect H7 coefficients."
        ),
    }
    write_json(run / "H7_event_only_technical_completion_audit.json", audit)

    print(
        json.dumps(
            {
                "status": "H7_INDIA_EVENT_ONLY_COMPLETION_OK",
                "market": MARKET,
                "events_detected": int(len(events)),
                "valid_event_summaries": int(len(valid)),
                "pre_study_rolling_operator_rows": int(len(pre_rows)),
                "rolling_first_valid": str(first_valid.date()),
                "summary": str(run / "summary.json"),
                "audit": str(run / "H7_event_only_technical_completion_audit.json"),
                "next_command": (
                    "python .\\run_h7_prospective.py collect "
                    "--root .\\runs\\h7_refractory_prospective "
                    "--run .\\runs\\h7_refractory_markets\\india"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
