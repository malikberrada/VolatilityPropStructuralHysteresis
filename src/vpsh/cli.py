from __future__ import annotations
import argparse,json
from pathlib import Path
from .native import backend_info
from .runtime import configure_logging, log_backend, progress, selected_backend, set_progress_enabled


def _add_runtime_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"], help="runtime log verbosity")


def main():
    p=argparse.ArgumentParser(prog="vpsh")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("backend")
    r=sub.add_parser("run"); r.add_argument("--config",required=True); r.add_argument("--universe",required=True); r.add_argument("--market",required=True,help="market key declared in CONFIG (e.g. US, EUROPE, JAPAN, CANADA)"); r.add_argument("--out",required=True); _add_runtime_flags(r)
    ra=sub.add_parser("run-all"); ra.add_argument("--config",required=True); ra.add_argument("--universe",required=True); ra.add_argument("--out-root",required=True); _add_runtime_flags(ra)
    st=sub.add_parser("selftest"); _add_runtime_flags(st)
    a=p.parse_args()
    if hasattr(a,"no_progress"):
        set_progress_enabled(not a.no_progress)
        configure_logging(a.log_level)
    if a.cmd=="backend":
        print(json.dumps(selected_backend(prefer_cuda=True),indent=2))
    elif a.cmd=="selftest":
        import numpy as np
        from .native import ridge_operator
        logger=configure_logging(a.log_level)
        b=log_backend(prefer_cuda=True)
        rng=np.random.default_rng(123); W,N=700,12
        A=np.zeros((N,N),dtype=np.float32); A[0,1]=.30; A[3,7]=-.20; A[8,2]=.15
        X=rng.normal(size=(W,N)).astype(np.float32); Y=(X@A.T+.01*rng.normal(size=(W,N))).astype(np.float32)
        with progress(total=1,desc=f"selftest [{b['selected_compute_backend']}]",unit="fit") as bar:
            Ah=ridge_operator(X,Y,0.001*W,prefer_cuda=True); bar.update(1)
        rel=float(np.linalg.norm(Ah-A)/np.linalg.norm(A))
        logger.info("selftest ridge relative error=%.6f",rel)
        print(json.dumps({"backend":backend_info(),"ridge_relative_error":rel,"pass":bool(rel<0.10)},indent=2))
        if rel>=0.10: raise SystemExit(2)
    elif a.cmd=="run-all":
        from .pipeline import run_market
        root=Path(a.out_root); results={}
        markets=("US","EUROPE","JAPAN")
        for m in progress(markets,total=len(markets),desc="VPSH run-all",unit="market"):
            results[m]=run_market(a.config,a.universe,m,root/m.lower())
        (root/"cross_market_summary.json").write_text(json.dumps(results,indent=2,default=str),encoding="utf-8")
        print(json.dumps(results,indent=2,default=str))
    else:
        from .pipeline import run_market
        s=run_market(a.config,a.universe,a.market,a.out)
        print(json.dumps(s,indent=2,default=str))

if __name__=="__main__": main()
