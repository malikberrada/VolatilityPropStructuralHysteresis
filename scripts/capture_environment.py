from __future__ import annotations
import json, platform, subprocess, sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

PACKAGES=["vpsh","numpy","pandas","scipy","scikit-learn","pyarrow","PyYAML","yfinance","tqdm","matplotlib","cryptography","pybind11","setuptools","pip"]

def v(name):
    try: return version(name)
    except PackageNotFoundError: return None

def git(cmd):
    try: return subprocess.check_output(["git",*cmd],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception: return None

def main():
    from vpsh.runtime import selected_backend
    out={
      "python":sys.version,
      "executable":sys.executable,
      "platform":platform.platform(),
      "packages":{p:v(p) for p in PACKAGES},
      "backend":selected_backend(prefer_cuda=True),
      "git_commit":git(["rev-parse","HEAD"]),
      "git_status":git(["status","--porcelain"]),
    }
    p=Path("reproducibility_environment.json")
    p.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
    print(f"Wrote {p}")

if __name__=="__main__":
    main()
