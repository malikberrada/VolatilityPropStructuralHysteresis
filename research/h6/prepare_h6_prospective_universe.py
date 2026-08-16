from __future__ import annotations
import argparse, json
from vpsh.h6_prospective import freeze_prospective_universe


def main():
    p=argparse.ArgumentParser(description="Freeze and clean H6 prospective local-primary ordinary-equity universes through yfinance")
    p.add_argument("--protocol", default="config/h6_prospective.yaml")
    p.add_argument("--base-research", default="config/research.yaml")
    p.add_argument("--out-universe", default="data/universe_h6_prospective.csv")
    p.add_argument("--out-research", default="config/research_h6_prospective.yaml")
    p.add_argument("--out-manifest", default="data/universe_h6_prospective_manifest.json")
    a=p.parse_args()
    r=freeze_prospective_universe(a.protocol,a.base_research,a.out_universe,a.out_research,a.out_manifest)
    print(json.dumps(r,indent=2))

if __name__=="__main__": main()
