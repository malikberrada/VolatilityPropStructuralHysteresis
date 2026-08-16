# Data

The source archive supplied for this GitHub cleanup did **not** contain the publication `universe.csv` or Yahoo OHLCV caches.

For the paper replication, place the frozen candidate universe at:

```text
data/universe.csv
```

It must satisfy:

- SHA-256: `f46c342bc075d89c4e0b53f617947276f5f917581062853a4a13e52fca20e5c5`
- rows (excluding header): 1,328
- US: 503
- EUROPE: 600
- JAPAN: 225

Verify it with:

```bash
python scripts/verify_universe.py
```

Yahoo Finance data are downloaded at runtime through `yfinance`. Yahoo data and metadata can change over time, so exact bitwise replication also requires archiving the generated `cache/` directories for a release/DOI artifact. Those caches are deliberately excluded from Git.
