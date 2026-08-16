# Contributing

1. Create a branch for each change.
2. Do not modify a preregistered/frozen protocol in place after outcomes have been inspected; create a new protocol version.
3. Keep network/data acquisition changes separate from inferential changes.
4. Run `pytest -q` and `vpsh selftest --no-progress`.
5. Update `CHANGELOG.md` for scientific or reproducibility changes.
6. Never commit private keys, Yahoo caches, credentials, or unblinded prospective payloads.
