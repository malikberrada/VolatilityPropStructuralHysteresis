# Public release checklist

- [ ] Restore `data/universe.csv` and verify it with `python scripts/verify_universe.py`.
- [ ] Run `vpsh selftest --no-progress` and `pytest -q`.
- [ ] Archive Yahoo `cache/` directories outside Git for byte-level replication.
- [ ] Run `python scripts/capture_environment.py` and save a full `pip freeze`.
- [ ] Choose a software license before public release; the supplied source archive contained none.
- [ ] Add the final SSRN URL/identifier to `CITATION.cff` and `README.md` when available.
- [ ] Recommended paper-code tag: `v0.1.4-paper`.
