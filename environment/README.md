# Environment snapshots

`known-working-direct-py312-win.txt` records direct versions visible in the project's installation logs. It is **not** presented as a full lockfile because the original source archive did not include `pip freeze`.

For an archival release, install the environment and run:

```bash
python scripts/capture_environment.py
python -m pip freeze > environment/pip-freeze.txt
```

Archive the resulting files with the release used for the paper.
