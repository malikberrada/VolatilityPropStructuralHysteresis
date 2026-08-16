from __future__ import annotations
import argparse, math, json
from scipy import stats

SE_MARKET_REF=0.12452526053527155
N_MARKET_REF=15
SE_EPISODE_REF=0.08603174060909086
N_EPISODE_REF=37

def power(beta_abs,se_ref,n_ref,n,alpha=.05):
    se=se_ref*math.sqrt(n_ref/n)
    df=n-1
    crit=stats.t.ppf(alpha,df)
    ncp=-abs(beta_abs)/se
    return float(stats.nct.cdf(crit,df,ncp))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--beta",type=float,default=.18)
    p.add_argument("--markets",type=int,default=80)
    p.add_argument("--episodes",type=int,default=93)
    a=p.parse_args()
    pm=power(a.beta,SE_MARKET_REF,N_MARKET_REF,a.markets)
    pe=power(a.beta,SE_EPISODE_REF,N_EPISODE_REF,a.episodes)
    print(json.dumps({
      "beta_abs":a.beta,
      "market_power":pm,
      "episode_power":pe,
      "bonferroni_lower_bound_joint_power":max(0,pm+pe-1)
    },indent=2))
if __name__=="__main__":
    main()
