from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path

def run(cmd):
    print("+"," ".join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),check=True)

def main():
    ap=argparse.ArgumentParser(description="Reproduce the paper's US/Europe/Japan VPSH runs.")
    ap.add_argument("--config",default="config/research.yaml")
    ap.add_argument("--universe",default="data/universe.csv")
    ap.add_argument("--out-root",default="runs/paper")
    ap.add_argument("--skip-universe-check",action="store_true")
    a=ap.parse_args()
    if not a.skip_universe_check:
        run([sys.executable,"scripts/verify_universe.py","--universe",a.universe])
    root=Path(a.out_root)
    for market in ("US","EUROPE","JAPAN"):
        run(["vpsh","run","--config",a.config,"--universe",a.universe,"--market",market,"--out",root/market.lower()])
    run([sys.executable,"scripts/summarize_results.py","--root",root])

if __name__=="__main__":
    main()
