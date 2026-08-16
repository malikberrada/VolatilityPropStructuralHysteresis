from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--universe",default="data/universe.csv")
    ap.add_argument("--manifest",default="data/universe_manifest.json")
    a=ap.parse_args()
    u=Path(a.universe); m=Path(a.manifest)
    if not u.exists():
        raise SystemExit(f"MISSING: {u}\nPlace the frozen publication universe here before claiming exact replication.")
    manifest=json.loads(m.read_text(encoding="utf-8"))
    got=sha256_file(u)
    df=pd.read_csv(u)
    if not {"market","ticker"}.issubset(df.columns):
        raise SystemExit("FAIL: universe must contain market,ticker")
    counts={str(k):int(v) for k,v in df["market"].astype(str).str.upper().value_counts().to_dict().items()}
    ok_hash=(got==manifest["sha256"])
    ok_rows=(len(df)==int(manifest["rows_excluding_header"]))
    ok_counts=all(counts.get(k,0)==int(v) for k,v in manifest["counts"].items())
    out={"file":str(u),"sha256":got,"expected_sha256":manifest["sha256"],"rows":len(df),"counts":counts,
         "hash_ok":ok_hash,"rows_ok":ok_rows,"counts_ok":ok_counts,"pass":bool(ok_hash and ok_rows and ok_counts)}
    print(json.dumps(out,indent=2))
    raise SystemExit(0 if out["pass"] else 2)

if __name__=="__main__":
    main()
