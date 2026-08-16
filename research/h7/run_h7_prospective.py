from __future__ import annotations
import argparse, json
from vpsh.h7_prospective import (
    init_protocol, protocol_status, next_market_command, collect_market,
    exclude_market, unblind_protocol, self_test,
)

def dump(x):
    print(json.dumps(x,indent=2,allow_nan=True))

def main():
    p=argparse.ArgumentParser(description="H7 structural refractory-state blinded replication")
    sp=p.add_subparsers(dest="cmd",required=True)

    q=sp.add_parser("init")
    q.add_argument("--protocol",default="config/h7_refractory_resolved.yaml")
    q.add_argument("--research",default="config/research_h7_refractory.yaml")
    q.add_argument("--universe",default="data/universe_h7_refractory.csv")
    q.add_argument("--universe-manifest",default="data/universe_h7_refractory_manifest.json")
    q.add_argument("--source-h6-definition",default="config/h6_susceptibility.yaml")
    q.add_argument("--origin-h6-root",default="runs/h6_prospective")
    q.add_argument("--exploratory-runs",nargs=3,required=True)
    q.add_argument("--root",default="runs/h7_refractory_prospective")
    q.add_argument("--private-key-out",required=True)

    q=sp.add_parser("status")
    q.add_argument("--root",default="runs/h7_refractory_prospective")

    q=sp.add_parser("next")
    q.add_argument("--root",default="runs/h7_refractory_prospective")

    q=sp.add_parser("collect")
    q.add_argument("--root",default="runs/h7_refractory_prospective")
    q.add_argument("--run",required=True)

    q=sp.add_parser("exclude")
    q.add_argument("--root",default="runs/h7_refractory_prospective")
    q.add_argument("--market",required=True)
    q.add_argument("--reason",required=True)
    q.add_argument("--evidence-file")

    q=sp.add_parser("unblind")
    q.add_argument("--root",default="runs/h7_refractory_prospective")
    q.add_argument("--private-key",required=True)

    sp.add_parser("self-test")
    a=p.parse_args()

    if a.cmd=="init":
        dump(init_protocol(
            a.protocol,a.research,a.universe,a.universe_manifest,
            a.source_h6_definition,a.origin_h6_root,a.exploratory_runs,
            a.root,a.private_key_out
        ))
    elif a.cmd=="status":
        dump(protocol_status(a.root))
    elif a.cmd=="next":
        dump(next_market_command(a.root))
    elif a.cmd=="collect":
        dump(collect_market(a.root,a.run))
    elif a.cmd=="exclude":
        dump(exclude_market(a.root,a.market,a.reason,a.evidence_file))
    elif a.cmd=="unblind":
        dump(unblind_protocol(a.root,a.private_key))
    elif a.cmd=="self-test":
        r=self_test()
        dump(r)
        if not r["pass"]:
            raise SystemExit(2)

if __name__=="__main__":
    main()
