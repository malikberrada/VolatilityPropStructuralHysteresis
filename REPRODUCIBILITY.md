# Reproducibility protocol

## What this clean release preserves

The canonical implementation is `src/vpsh/` at package version `0.1.4`. Development patch directories, `.bak` files, `build/`, `*.egg-info`, IDE state, nested archives and `__pycache__` were deliberately excluded because they are not independent scientific inputs.

## Frozen scientific configuration

The paper path uses:

- `config/research.yaml`
- calibration: 2005-01-01 through 2014-12-31
- study start: 2015-01-01
- US: discovery
- Europe: external validation
- Japan: locked confirmatory
- daily Yahoo Finance OHLCV through `yfinance`
- maximum 180 selected assets per market
- event core: 60 assets
- event block: 84 sessions
- H3/H4 event horizons: 1, 5, 10, 21 sessions
- confirmatory alpha: 0.05

## Frozen candidate universe

`data/universe.csv` is required but was absent from the supplied source ZIP. Its expected SHA-256 and counts are stored in `data/universe_manifest.json`. `scripts/verify_universe.py` prevents an accidental replacement from being treated as the frozen paper universe.

## Live-data warning

A Git repository can freeze code/config/universe membership, but it cannot freeze Yahoo Finance's upstream service. A publication-grade archival release should additionally upload:

1. the exact `data/universe.csv`;
2. each paper run's `cache/` directory or a compressed/hash-addressed snapshot;
3. `study_manifest.json` from each run;
4. `reproducibility_environment.json`;
5. the final `summary.json`, H1/H2/H3/H4 JSON files and event tables.

Do not commit large raw caches to normal Git history. Store them in a DOI-bearing release archive and publish SHA-256 hashes here.

## Deterministic software checks

```bash
VPSH_NATIVE_CUDA=0 python -m pip install -e ".[dev]"
vpsh selftest --no-progress
pytest -q
```

## Paper execution

```bash
python scripts/verify_universe.py
python scripts/capture_environment.py
python scripts/reproduce_paper.py
```

## Expected output contract

For each market directory:

- `study_manifest.json`
- `backend.json`
- `selected_assets.csv`
- `B_star.npy`
- `H1_low_dimensionality.json`
- `H2_horizon_factorization.json`
- `events.json`
- `event_block_paths.parquet`
- `event_summaries.csv`
- `H3_shock_deformation.json`
- `H4_structural_hysteresis.json`
- `endpoint_decisions.json`
- `summary.json`
- `run.log`

The pipeline also computes later research outputs that are outside the current paper's evidentiary scope; the paper replication summary script intentionally reports H1–H4 only.
