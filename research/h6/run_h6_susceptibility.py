from __future__ import annotations
import argparse, json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description="VPSH H6: hysteretic shock susceptibility")
    p.add_argument("--config", default="config/research.yaml", help="original VPSH research config")
    p.add_argument("--h6-config", default="config/h6_susceptibility.yaml", help="frozen H6 design config")
    p.add_argument("--runs", nargs="+", help="completed market run directories, e.g. runs/us runs/europe runs/japan")
    p.add_argument("--out", default="runs/h6", help="H6 output directory")
    p.add_argument("--selftest", action="store_true")
    a=p.parse_args()
    from vpsh.h6_susceptibility import run_h6, selftest
    if a.selftest:
        r=selftest(); print(json.dumps(r,indent=2)); raise SystemExit(0 if r.get("pass") else 2)
    if not a.runs:
        p.error("--runs is required unless --selftest is used")
    r=run_h6(a.config,a.h6_config,a.runs,a.out)
    print(json.dumps(r,indent=2,default=str))

if __name__=="__main__":
    main()
