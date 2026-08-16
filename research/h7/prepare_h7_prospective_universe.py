from __future__ import annotations
import argparse, json
from vpsh.h7_prospective import freeze_h7_universe

def main():
    p=argparse.ArgumentParser(description="Freeze H7 refractory-state temporally disjoint validation universe")
    p.add_argument("--protocol",default="config/h7_refractory.yaml")
    p.add_argument("--base-research",default="config/research.yaml")
    p.add_argument("--out-universe",default="data/universe_h7_refractory.csv")
    p.add_argument("--out-research",default="config/research_h7_refractory.yaml")
    p.add_argument("--out-manifest",default="data/universe_h7_refractory_manifest.json")
    p.add_argument("--out-resolved-protocol",default="config/h7_refractory_resolved.yaml")
    a=p.parse_args()
    out=freeze_h7_universe(
        a.protocol,a.base_research,a.out_universe,a.out_research,
        a.out_manifest,a.out_resolved_protocol
    )
    print(json.dumps(out,indent=2,allow_nan=True))

if __name__=="__main__":
    main()
