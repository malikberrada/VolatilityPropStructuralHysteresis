$ErrorActionPreference = "Stop"
Write-Host "=== VPSH reproducible Windows install ==="
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]" -v
& .\.venv\Scripts\vpsh.exe backend
& .\.venv\Scripts\vpsh.exe selftest --no-progress
& .\.venv\Scripts\python.exe -m pytest -q
Write-Host "VPSH_INSTALL_AND_TEST_OK"
