from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from . import h6_prospective as core


H7_PROTOCOL_VERSION = "H7P-v1.0.3-refractory-temporal-replication-robust-benchmark-preflight"


def _read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json(path: str | Path, obj: Any) -> None:
    core._write_json(Path(path), obj)


def _load_cfg(path: str | Path) -> tuple[Path, dict]:
    p = Path(path)
    obj = yaml.safe_load(p.read_text(encoding="utf-8-sig"))
    return p, obj.get("h7_prospective", obj)


def _sha256(path: str | Path) -> str:
    return core._sha256_file(Path(path))


def _index_naive(idx) -> pd.DatetimeIndex:
    x = pd.DatetimeIndex(pd.to_datetime(idx))
    if x.tz is not None:
        x = x.tz_localize(None)
    return x


def _close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        for key in (("Close", ticker), (ticker, "Close")):
            if key in df.columns:
                return pd.to_numeric(df[key], errors="coerce").dropna()
        try:
            x = df.xs("Close", axis=1, level=0)
            if x.shape[1]:
                return pd.to_numeric(x.iloc[:, 0], errors="coerce").dropna()
        except Exception:
            pass
    if "Close" in df.columns:
        return pd.to_numeric(df["Close"], errors="coerce").dropna()
    return pd.Series(dtype=float)



def _benchmark_history_robust(ticker: str, pre: dict) -> tuple[pd.Series, list[dict]]:
    """Retrieve benchmark Close through pre-specified independent yfinance paths.

    This is acquisition robustness only. It never changes the benchmark symbol,
    validation dates, minimum rows, or any H7 outcome definition.
    """
    import yfinance as yf

    start = str(pre["download_start"])
    end = str(pre["download_end"])
    retries = max(1, int(pre.get("download_retries", 3)))
    backoff = max(0.0, float(pre.get("retry_backoff_seconds", 1.0)))
    attempts: list[dict] = []

    def accept(df, path_name: str, attempt_no: int):
        s = _close_series(df, ticker)
        if s.empty:
            attempts.append({
                "ticker": ticker,
                "path": path_name,
                "attempt": attempt_no,
                "status": "EMPTY",
            })
            return None
        idx = _index_naive(s.index)
        s = pd.Series(s.to_numpy(float), index=idx).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        s = s[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(end))]
        if s.empty:
            attempts.append({
                "ticker": ticker,
                "path": path_name,
                "attempt": attempt_no,
                "status": "EMPTY_AFTER_CLIP",
            })
            return None
        attempts.append({
            "ticker": ticker,
            "path": path_name,
            "attempt": attempt_no,
            "status": "DATA",
            "rows": int(s.notna().sum()),
            "first": str(s.dropna().index.min().date()),
            "last": str(s.dropna().index.max().date()),
        })
        return s.dropna()

    # Path A: single-symbol yf.download.
    for attempt in range(1, retries + 1):
        try:
            d = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                repair=False,
                actions=False,
                progress=False,
                threads=False,
                timeout=30,
            )
            s = accept(d, "yf.download(single,start/end)", attempt)
            if s is not None:
                return s, attempts
        except Exception as exc:
            attempts.append({
                "ticker": ticker,
                "path": "yf.download(single,start/end)",
                "attempt": attempt,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if attempt < retries and backoff:
            time.sleep(backoff * (2 ** (attempt - 1)))

    # Path B: per-ticker history with explicit dates.
    for attempt in range(1, retries + 1):
        try:
            h = yf.Ticker(ticker).history(
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                repair=False,
                actions=False,
                keepna=True,
                timeout=30,
                raise_errors=True,
            )
            s = accept(h, "Ticker.history(start/end)", attempt)
            if s is not None:
                return s, attempts
        except Exception as exc:
            attempts.append({
                "ticker": ticker,
                "path": "Ticker.history(start/end)",
                "attempt": attempt,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if attempt < retries and backoff:
            time.sleep(backoff * (2 ** (attempt - 1)))

    # Path C: max history, then deterministic local clipping.
    # This often survives Yahoo failures on long explicit historical start/end ranges.
    for attempt in range(1, retries + 1):
        try:
            h = yf.Ticker(ticker).history(
                period="max",
                interval="1d",
                auto_adjust=False,
                repair=False,
                actions=False,
                keepna=True,
                timeout=30,
                raise_errors=True,
            )
            s = accept(h, "Ticker.history(period=max)", attempt)
            if s is not None:
                return s, attempts
        except Exception as exc:
            attempts.append({
                "ticker": ticker,
                "path": "Ticker.history(period=max)",
                "attempt": attempt,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })
        if attempt < retries and backoff:
            time.sleep(backoff * (2 ** (attempt - 1)))

    return pd.Series(dtype=float), attempts

def resolve_benchmarks_and_protocol(
    protocol_config: str | Path,
    resolved_protocol_out: str | Path,
) -> dict:
    """Resolve benchmark candidates using ONLY objective pre-H7 coverage guards.

    No H7 pair/outcome is constructed here.
    """
    import yfinance as yf

    src_path, cfg = _load_cfg(protocol_config)
    pre = cfg["benchmark_preflight"]
    primary_names = {str(x["name"]).upper() for x in cfg.get("primary_markets", [])}
    all_entries = [copy.deepcopy(x) for x in cfg.get("primary_markets", [])] + [
        copy.deepcopy(x) for x in cfg.get("reserve_markets", [])
    ]

    resolved = {}
    unavailable = {}
    for entry in all_entries:
        name = str(entry["name"]).upper()
        attempts = []
        selected = None
        for ticker in entry.get("benchmark_candidates", []):
            s, acquisition_attempts = _benchmark_history_robust(str(ticker), pre)
            attempts.extend(acquisition_attempts)
            if s.empty:
                attempts.append({
                    "ticker": str(ticker),
                    "status": "FAIL_ALL_ACQUISITION_PATHS",
                })
                continue
            idx = _index_naive(s.index)
            first = idx.min()
            last = idx.max()
            ok = (
                int(s.notna().sum()) >= int(pre["minimum_rows"])
                and first <= pd.Timestamp(pre["must_start_by"])
                and last >= pd.Timestamp(pre["must_end_on_or_after"])
            )
            attempts.append({
                "ticker": str(ticker),
                "status": "PASS" if ok else "FAIL_COVERAGE",
                "rows": int(s.notna().sum()),
                "first": str(first.date()),
                "last": str(last.date()),
                "coverage_guard": {
                    "minimum_rows": int(pre["minimum_rows"]),
                    "must_start_by": str(pre["must_start_by"]),
                    "must_end_on_or_after": str(pre["must_end_on_or_after"]),
                },
            })
            if ok:
                selected = str(ticker)
                break

        if selected is None:
            tier = "primary" if name in primary_names else "reserve"
            unavailable[name] = {
                "reason": "benchmark_preflight_failed",
                "tier": tier,
                "attempts": attempts,
                "status": "UNAVAILABLE_AT_FREEZE",
            }
            # Coverage failure is an objective pre-outcome availability failure.
            # Do not weaken the temporal window and do not substitute a benchmark
            # after seeing H7 outcomes. The market is simply unavailable at freeze.
            continue
        x = copy.deepcopy(entry)
        x["benchmark"] = selected
        x.pop("benchmark_candidates", None)
        resolved[name] = {"entry": x, "attempts": attempts, "selected_benchmark": selected}

    min_primary = int(
        pre.get(
            "minimum_available_primary_markets_after_preflight",
            cfg.get("stopping_rule", {}).get("minimum_successful_new_markets", 10),
        )
    )
    available_primary = [
        str(x["name"]).upper()
        for x in cfg.get("primary_markets", [])
        if str(x["name"]).upper() in resolved
    ]
    if len(available_primary) < min_primary:
        raise RuntimeError(
            "H7 benchmark preflight leaves too few primary markets: "
            f"{len(available_primary)} < {min_primary}. "
            f"Available primary={available_primary}; unavailable={list(unavailable)}"
        )

    out_cfg = copy.deepcopy(cfg)
    out_cfg["primary_markets"] = [
        resolved[str(x["name"]).upper()]["entry"]
        for x in cfg.get("primary_markets", [])
        if str(x["name"]).upper() in resolved
    ]
    out_cfg["reserve_markets"] = [
        resolved[str(x["name"]).upper()]["entry"]
        for x in cfg.get("reserve_markets", [])
        if str(x["name"]).upper() in resolved
    ]
    out_cfg["benchmark_preflight_resolution"] = {
        "source_protocol_sha256": _sha256(src_path),
        "available": {
            m: {
                "selected_benchmark": a["selected_benchmark"],
                "attempts": a["attempts"],
            }
            for m, a in resolved.items()
        },
        "unavailable_reserves": unavailable,
        "selection_rule": "first pre-specified benchmark candidate satisfying the frozen coverage guard",
    }

    out = Path(resolved_protocol_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(out_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return {
        "resolved_protocol": str(out),
        "resolved_protocol_sha256": _sha256(out),
        "available_markets": list(resolved),
        "available_primary_markets": available_primary,
        "unavailable_at_freeze": unavailable,
    }


def freeze_h7_universe(
    protocol_config: str | Path,
    base_research: str | Path,
    out_universe: str | Path,
    out_research: str | Path,
    out_manifest: str | Path,
    resolved_protocol_out: str | Path,
) -> dict:
    resolution = resolve_benchmarks_and_protocol(protocol_config, resolved_protocol_out)
    manifest = core.freeze_prospective_universe(
        resolved_protocol_out,
        base_research,
        out_universe,
        out_research,
        out_manifest,
    )

    _, cfg = _load_cfg(resolved_protocol_out)
    tw = cfg["temporal_replication"]

    rp = Path(out_research)
    research = yaml.safe_load(rp.read_text(encoding="utf-8-sig"))
    research.setdefault("global", {})
    research["global"]["study_end"] = str(tw["study_end"])
    research["global"]["h7_refractory_temporal_replication"] = True
    for market, mc in research.get("markets", {}).items():
        mc["calibration_start"] = str(tw["calibration_start"])
        mc["calibration_end"] = str(tw["calibration_end"])
        mc["study_start"] = str(tw["study_start"])
        mc["h7_refractory"] = True
        mc["h7_study_end"] = str(tw["study_end"])
    rp.write_text(
        yaml.safe_dump(research, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    mp = Path(out_manifest)
    m = _read_json(mp)
    m["h7_protocol_version"] = H7_PROTOCOL_VERSION
    m["h7_design_status"] = cfg["design_status"]
    m["h7_temporal_replication"] = tw
    m["h7_benchmark_preflight"] = resolution
    m["prospective_research_config_sha256"] = _sha256(rp)
    m["resolved_protocol_config_sha256"] = _sha256(resolved_protocol_out)
    _write_json(mp, m)
    return m


def _last_audit_entry(root: Path) -> dict:
    p = root / "H6P_audit_log.jsonl"
    lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(lines[-1]) if lines else {}


def _make_definition_lock(
    source_h6_definition: str | Path,
    origin_h6_root: str | Path,
    out_path: str | Path,
) -> dict:
    origin = Path(origin_h6_root)
    status = core.protocol_status(origin)
    if not status.get("unblinded"):
        raise RuntimeError("H7 requires H6P to be genuinely unblinded: it is the hypothesis-generation origin.")
    summary_path = origin / "H6P_summary.json"
    if not summary_path.exists():
        raise RuntimeError("H6P_summary.json missing from the H7 discovery origin.")
    summary = _read_json(summary_path)
    primary = summary.get("primary_H6_plus", {})
    if not np.isfinite(float(primary.get("estimate", np.nan))):
        raise RuntimeError("H6P origin has no finite primary beta.")
    if float(primary["estimate"]) >= 0:
        raise RuntimeError(
            "H7 refractory direction was defined from a negative H6P discovery beta; "
            "origin beta is not negative, refusing this protocol."
        )

    last = _last_audit_entry(origin)
    if str(last.get("action", "")).upper() != "UNBLIND":
        raise RuntimeError("H6P audit does not end in UNBLIND; discovery-origin lock is inconsistent.")

    src = Path(source_h6_definition)
    source_obj = yaml.safe_load(src.read_text(encoding="utf-8-sig"))
    h6_pair_cfg = source_obj.get("h6", source_obj)
    obj = {
        "h6": h6_pair_cfg,
        "h7_origin": {
            "origin_root": str(origin.resolve()),
            "origin_summary_sha256": _sha256(summary_path),
            "origin_audit_last_entry_hash": last.get("entry_hash"),
            "origin_n_pairs": int(summary.get("n_pairs", 0)),
            "origin_n_markets": int(summary.get("n_markets", 0)),
            "origin_primary_beta": float(primary["estimate"]),
            "origin_primary_p_for_positive_H6": float(primary.get("p_value", np.nan)),
            "origin_primary_pass": bool(primary.get("pass", False)),
            "role": "hypothesis_generation_only_not_pooled",
        },
        "h7_primary": {
            "predictor": "C_recovery",
            "outcome": "D_shock_next",
            "controls": ["deltaS_next", "log1p_sessions_recovery_to_next_peak"],
            "hypothesis": "global beta < 0",
            "alternative": "less",
        },
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return obj["h7_origin"]


def init_protocol(
    protocol_config: str | Path,
    research_config: str | Path,
    universe_csv: str | Path,
    universe_manifest: str | Path,
    source_h6_definition: str | Path,
    origin_h6_root: str | Path,
    exploratory_runs: list[str | Path],
    root_dir: str | Path,
    private_key_out: str | Path,
) -> dict:
    root = Path(root_dir)
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(f"H7 root already exists and is non-empty: {root}")

    # core.init_protocol explicitly requires a new/empty protocol root.
    # Therefore the H7 definition lock is created as an immutable sibling file
    # BEFORE initialization, not inside the root. The core protocol lock then
    # SHA-locks that exact sibling path. This avoids pre-populating root.
    definition_lock = root.parent / f"{root.name}_definition_lock.yaml"
    if definition_lock.exists():
        raise FileExistsError(
            f"H7 definition lock already exists: {definition_lock}. "
            "Use a fresh H7 root/version rather than overwriting a scientific lock."
        )
    definition_lock.parent.mkdir(parents=True, exist_ok=True)
    origin = _make_definition_lock(source_h6_definition, origin_h6_root, definition_lock)
    try:
        status = core.init_protocol(
            protocol_config,
            research_config,
            universe_csv,
            universe_manifest,
            definition_lock,
            exploratory_runs,
            root,
            private_key_out,
        )
    except Exception:
        # If core initialization fails before a registry exists, remove the
        # just-created definition lock so the same command can be retried after
        # fixing a purely technical problem. Never remove it after INIT exists.
        if not (root / "H6P_registry.json").exists():
            definition_lock.unlink(missing_ok=True)
        raise
    # H6P_* filenames are inherited from the cryptographic collection engine.
    # H7 metadata makes the semantics explicit without mutating that engine.
    origin_lock = {
        "h7_protocol_version": H7_PROTOCOL_VERSION,
        "created_before_any_h7_market_collection": True,
        "origin": origin,
        "protocol_config_sha256": _sha256(protocol_config),
        "research_config_sha256": _sha256(research_config),
        "universe_csv_sha256": _sha256(universe_csv),
        "universe_manifest_sha256": _sha256(universe_manifest),
        "definition_lock_sha256": _sha256(definition_lock),
    }
    _write_json(root / "H7P_origin_lock.json", origin_lock)
    (root / "H7P_definition_lock.snapshot.yaml").write_bytes(definition_lock.read_bytes())
    core._append_audit(root, "H7_ORIGIN_LOCK", {
        "origin_summary_sha256": origin["origin_summary_sha256"],
        "origin_audit_last_entry_hash": origin["origin_audit_last_entry_hash"],
        "hypothesis": "global beta < 0",
        "H6_pairs_pooled_into_H7": 0,
    })
    return protocol_status(root)


def _state(root_dir: str | Path) -> tuple[Path, dict, dict, dict]:
    root, reg = core._load_registry(root_dir)
    lock = core._read_json(root / "H6P_protocol_lock.json")
    protocol_all = yaml.safe_load(Path(lock["protocol_config_path"]).read_text(encoding="utf-8-sig"))
    cfg = protocol_all.get("h7_prospective", protocol_all)
    return root, reg, lock, cfg


def protocol_status(root_dir: str | Path) -> dict:
    root, reg, lock, cfg = _state(root_dir)
    state = core._stopping_state(reg, lock)
    target = bool(state["target_reached"])
    exhausted = bool(state["all_prespecified_markets_exhausted"])
    if reg.get("unblinded"):
        status = "H7_UNBLINDED_COMPLETE"
    elif target:
        status = "BLINDED_H7_TARGET_REACHED"
    elif exhausted:
        status = "BLINDED_TARGET_UNMET_EXTENSION_REQUIRED"
    else:
        status = "BLINDED_H7_COLLECTING"

    next_market = None if target else core._next_market(reg, lock)
    market_map = core._market_map(cfg)
    spec = market_map.get(next_market) if next_market else None
    return {
        "status": status,
        "hypothesis": "H7-: global beta < 0",
        "minimum_successful_new_markets": int(lock["stopping_rule"]["minimum_successful_new_markets"]),
        "minimum_eligible_pairs": int(lock["stopping_rule"]["minimum_eligible_pairs"]),
        "successful_markets": int(reg.get("successful_markets", 0)),
        "eligible_pairs_total": int(reg.get("eligible_pairs_total", 0)),
        "target_reached": target,
        "all_prespecified_markets_exhausted": exhausted,
        "underpowered_final_possible": False,
        "underpowered_unblind_allowed": False,
        "extension_required": bool(exhausted and not target),
        "unblind_allowed": bool(target and not reg.get("unblinded")),
        "next_market": next_market,
        "next_benchmark": spec.get("benchmark") if spec else None,
        "stop_reached_after_market": reg.get("stop_reached_after_market"),
        "unblinded": bool(reg.get("unblinded", False)),
        "market_status": {m: x.get("status") for m, x in reg["markets"].items()},
        "temporal_window": cfg["temporal_replication"],
        "note": (
            "No H7 beta, coefficient sign, p-value, nonlinear coefficient, or interaction "
            "coefficient is computed/revealed during collection. There is no underpowered-release path."
        ),
    }


def next_market_command(root_dir: str | Path) -> dict:
    root, reg, lock, cfg = _state(root_dir)
    st = protocol_status(root)
    if st["target_reached"]:
        return {"next_market": None, "message": "H7 target reached. Stop collection and unblind exactly once."}
    m = core._next_market(reg, lock)
    if m is None:
        return {
            "next_market": None,
            "message": (
                "All frozen H7 markets exhausted below target. Remain blinded. "
                "Underpowered unblinding is forbidden; create a separately versioned outcome-blind extension."
            ),
            "extension_required": True,
        }
    run_dir = f"runs/h7_refractory_markets/{m.lower()}"
    return {
        "next_market": m,
        "command": (
            f'vpsh run `\n'
            f'  --config "{lock["research_config_path"]}" `\n'
            f'  --universe "{lock["universe_csv_path"]}" `\n'
            f'  --market {m} `\n'
            f'  --out {run_dir}'
        ),
        "run_dir": run_dir,
    }


def collect_market(root_dir: str | Path, run_dir: str | Path) -> dict:
    core.collect_market(root_dir, run_dir)
    return protocol_status(root_dir)


def exclude_market(
    root_dir: str | Path,
    market: str,
    reason: str,
    evidence_file: str | Path | None = None,
) -> dict:
    core.exclude_market(root_dir, market, reason, evidence_file)
    return protocol_status(root_dir)


def _holm_two(p1: float, p2: float) -> tuple[float, float]:
    ps = np.asarray([p1, p2], float)
    order = np.argsort(ps)
    adj = np.empty(2, float)
    running = 0.0
    for rank, idx in enumerate(order):
        v = min(1.0, (2 - rank) * ps[idx])
        running = max(running, v)
        adj[idx] = running
    return float(adj[0]), float(adj[1])


def _fit_h7(pairs: pd.DataFrame, cfg: dict) -> dict:
    d = core._prepare_standardized(pairs)
    primary = core._parameter_result(
        d,
        ["C_z", "deltaS_z", "logage_z"],
        "C_z",
        "less",
    )

    alpha = float(cfg.get("primary_model", {}).get("alpha", 0.05))
    primary["hypothesis"] = "global beta < 0"
    primary["pass"] = bool(
        np.isfinite(primary.get("estimate", np.nan))
        and float(primary["estimate"]) < 0
        and np.isfinite(primary.get("p_value", np.nan))
        and float(primary["p_value"]) < alpha
    )
    primary["confirmatory_interpretation"] = (
        "SUPPORTED: refractory-state hypothesis confirmed under the locked H7 rule"
        if primary["pass"]
        else "NOT SUPPORTED under the locked H7 rule"
    )

    meta = core._meta_reml(d)
    if meta.get("status") == "ok":
        t_hk = float(meta["t_HK"])
        df_hk = int(meta["df"])
        meta["p_negative_HK"] = float(stats.t.cdf(t_hk, df=df_hk))
        meta["alternative"] = "less"
        meta["robustness_direction_supported"] = bool(
            np.isfinite(meta["global_beta_REML"])
            and float(meta["global_beta_REML"]) < 0
            and meta["p_negative_HK"] < alpha
        )

    d2 = d.copy()
    d2["C2_centered"] = d2["C_z"] ** 2 - float(np.mean(d2["C_z"] ** 2))
    nonlinear = core._parameter_result(
        d2,
        ["C_z", "C2_centered", "deltaS_z", "logage_z"],
        "C2_centered",
        "two_sided",
    )

    d3 = d.copy()
    d3["CxS"] = d3["C_z"] * d3["deltaS_z"]
    interaction = core._parameter_result(
        d3,
        ["C_z", "deltaS_z", "CxS", "logage_z"],
        "CxS",
        "less",
    )
    interaction["hypothesis"] = "scar × next-shock interaction < 0 (attenuation)"

    p_nl = float(nonlinear["p_value"])
    p_ix = float(interaction["p_value"])
    adj_nl, adj_ix = _holm_two(p_nl, p_ix)
    holm_alpha = float(cfg.get("secondary_family", {}).get("holm_alpha", 0.05))
    holm = {
        "nonlinear": {
            "raw_p": p_nl,
            "holm_p": adj_nl,
            "pass": bool(adj_nl < holm_alpha),
        },
        "scar_x_shock_attenuation": {
            "raw_p": p_ix,
            "holm_p": adj_ix,
            "pass": bool(
                adj_ix < holm_alpha
                and np.isfinite(interaction.get("estimate", np.nan))
                and float(interaction["estimate"]) < 0
            ),
        },
    }

    return {
        "design_status": cfg["design_status"],
        "protocol_version": cfg["protocol_version"],
        "temporal_replication": cfg["temporal_replication"],
        "n_pairs": int(len(d)),
        "n_markets": int(d["market"].nunique()),
        "pairs_by_market": {str(k): int(v) for k, v in d.groupby("market").size().to_dict().items()},
        "primary_H7_minus": primary,
        "meta_analytic_robustness": meta,
        "secondary_nonlinearity": nonlinear,
        "secondary_scar_x_shock_attenuation": interaction,
        "secondary_Holm": holm,
        "target_reached": True,
        "underpowered_final": False,
        "underpowered_final_possible": False,
        "multiplicity_policy": (
            "The linear H7- beta is the sole primary endpoint. Nonlinearity and negative "
            "scar×shock attenuation form a two-test secondary Holm family and cannot rescue H7-."
        ),
    }


def unblind_protocol(root_dir: str | Path, private_key: str | Path) -> dict:
    root, reg, lock, cfg = _state(root_dir)
    if reg.get("unblinded"):
        return _read_json(root / "H7P_summary.json")

    state = core._stopping_state(reg, lock)
    if not state["target_reached"]:
        raise RuntimeError(
            "H7 blind cannot be lifted: the fully powered stopping rule is not reached. "
            "There is deliberately NO --allow-underpowered-final option."
        )

    private_key = Path(private_key)
    core._require_crypto()
    prv = core.serialization.load_pem_private_key(private_key.read_bytes(), password=None)
    pub_pem = prv.public_key().public_bytes(
        core.serialization.Encoding.PEM,
        core.serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if core._sha256_bytes(pub_pem) != lock["key_info_public"]["public_key_sha256"]:
        raise RuntimeError("private key does not match the H7 protocol public key")

    frames = []
    for market, st in reg["markets"].items():
        if st.get("status") != "collected":
            continue
        audit = core._read_json(root / "market_audit" / f"{market}.json")
        run_dir = Path(st["run_dir"])
        current = core._source_artifact_hashes(run_dir)
        if current != audit["source_artifact_hashes"]:
            raise RuntimeError(f"{market}: source run artifacts changed after blinded H7 collection")
        enc_path = root / "encrypted" / f"{market}.h6p.enc.json"
        if core._sha256_file(enc_path) != st["encrypted_payload_sha256"]:
            raise RuntimeError(f"{market}: encrypted payload changed after collection")
        raw = core._decrypt_payload(private_key, core._read_json(enc_path))
        obj = json.loads(raw)
        d = pd.DataFrame(obj["pairs"])
        if len(d) != int(audit["eligible_pairs"]):
            raise RuntimeError(f"{market}: decrypted H7 pair count mismatch")
        frames.append(d)

    if not frames:
        raise RuntimeError("no H7 collected payloads")
    pairs = pd.concat(frames, ignore_index=True)

    # Hard temporal-disjointness gate.
    tw = cfg["temporal_replication"]
    prev = pd.to_datetime(pairs["previous_peak_date"], errors="coerce")
    nxt = pd.to_datetime(pairs["next_peak_date"], errors="coerce")
    bad = (
        prev.isna()
        | nxt.isna()
        | (prev < pd.Timestamp(tw["study_start"]))
        | (nxt > pd.Timestamp(tw["study_end"]))
        | (nxt >= pd.Timestamp(tw["disjoint_from_h6p_study_start"]))
    )
    if bool(bad.any()):
        sample = pairs.loc[bad, ["market", "previous_peak_date", "next_peak_date"]].head(10)
        raise RuntimeError(
            "H7 temporal-disjointness lock failed; refusing inference. "
            f"Offending rows: {sample.to_dict(orient='records')}"
        )

    # Exact public target must still match decrypted rows.
    if len(pairs) < int(lock["stopping_rule"]["minimum_eligible_pairs"]):
        raise RuntimeError("decrypted H7 pair count is below the locked target")
    if pairs["market"].nunique() < int(lock["stopping_rule"]["minimum_successful_new_markets"]):
        raise RuntimeError("decrypted H7 market count is below the locked target")

    result = _fit_h7(pairs, cfg)
    pairs.to_csv(root / "H7P_unblinded_pair_dataset.csv", index=False)
    _write_json(root / "H7P_primary.json", result["primary_H7_minus"])
    _write_json(root / "H7P_meta_analytic_robustness.json", result["meta_analytic_robustness"])
    _write_json(root / "H7P_secondary.json", {
        "nonlinearity": result["secondary_nonlinearity"],
        "scar_x_shock_attenuation": result["secondary_scar_x_shock_attenuation"],
        "Holm": result["secondary_Holm"],
    })
    _write_json(root / "H7P_summary.json", result)

    p = result["primary_H7_minus"]
    report = [
        "# H7 Structural Refractory-State Validation",
        "",
        "**Status: FULLY_POWERED_H7_UNBLINDED**",
        "",
        f"Temporally disjoint validation window: **{tw['study_start']} to {tw['study_end']}**.",
        f"Eligible shock pairs: **{result['n_pairs']}** across **{result['n_markets']}** markets.",
        "",
        "## Primary H7-",
        f"Global standardized beta = **{p['estimate']:.6g}**.",
        f"One-sided (less) market-jackknife p = **{p['p_value']:.6g}**.",
        f"PASS = **{p['pass']}**.",
        "",
        "H7 tests whether persistent unresolved structural hysteresis is associated with a lower structural response to the next volatility shock.",
        "",
        "H6P is the hypothesis-generation origin only. Its 59 pairs are not pooled into this primary H7 estimate.",
        "",
        "Candidate universes are current-listed Yahoo snapshots; historical validation therefore retains a current-listing/survivorship-selection limitation.",
    ]
    (root / "H7P_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    reg["unblinded"] = True
    reg["status"] = "H7_UNBLINDED_COMPLETE"
    core._save_registry(root, reg, "UNBLIND_H7", {
        "underpowered": False,
        "n_markets": result["n_markets"],
        "n_pairs": result["n_pairs"],
        "primary_pass": p["pass"],
        "primary_beta": p["estimate"],
        "primary_p_less": p["p_value"],
    })
    return result


def self_test(seed: int = 20260817) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    true_beta = -0.45
    for m in range(12):
        bm = true_beta + rng.normal(0, 0.06)
        for i in range(12):
            c = rng.normal()
            ds = rng.normal()
            age = rng.normal()
            y = bm * c + 0.15 * ds + 0.08 * age + rng.normal(0, 0.45)
            next_peak = pd.Timestamp("2006-01-03") + pd.Timedelta(days=90 * i + 3 * m)
            rows.append({
                "market": f"M{m:02d}",
                "previous_peak_date": next_peak - pd.Timedelta(days=45),
                "recovery_date": next_peak - pd.Timedelta(days=20),
                "next_peak_date": next_peak,
                "C_recovery": c,
                "D_shock_next": y,
                "deltaS_next": ds,
                "log1p_sessions_recovery_to_next_peak": age,
            })
    df = pd.DataFrame(rows)
    d = core._prepare_standardized(df)
    r = core._parameter_result(d, ["C_z", "deltaS_z", "logage_z"], "C_z", "less")
    ok = bool(r["estimate"] < 0 and r["p_value"] < 0.05)
    return {
        "pass": ok,
        "true_beta": true_beta,
        "estimated_beta": float(r["estimate"]),
        "p_less": float(r["p_value"]),
        "alternative": r["alternative"],
    }
