from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default="runs/paper")
    ap.add_argument("--out",default=None)
    a=ap.parse_args()
    root=Path(a.root)
    rows=[]
    for market in ("us","europe","japan"):
        d=root/market
        if not (d/"summary.json").exists():
            continue
        s=read(d/"summary.json")
        h1=s.get("H1",{}); h2=s.get("H2",{}); h3=s.get("H3",{}); h4=s.get("H4",{})
        rows.append({
          "market":s.get("market"),
          "role":s.get("role"),
          "n_assets":s.get("n_assets"),
          "n_events":s.get("n_events"),
          "H1_stable_rank":h1.get("stable_rank"),
          "H1_rank90":h1.get("rank90"),
          "H2_factorization_fraction":h2.get("median_factorization_fraction_calm"),
          "H3_median_shock_minus_pre_D":h3.get("median_shock_minus_pre_D"),
          "H3_p":h3.get("wilcoxon_shock_gt_pre_p"),
          "H4_median_gap":h4.get("median_H_mean_gap"),
          "H4_p":h4.get("wilcoxon_H_greater_p"),
          "H4_tauB_right_censored_fraction":h4.get("tau_B_right_censored_fraction"),
          "H4_tau_order_fraction":h4.get("fraction_tauB_gt_tauV_identified"),
          "H4_tau_sign_p":h4.get("sign_tau_gap_greater_p"),
        })
    df=pd.DataFrame(rows)
    out=Path(a.out) if a.out else root/"paper_results_summary.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {out}")

if __name__=="__main__":
    main()
