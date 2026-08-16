from __future__ import annotations
import argparse, json, math
from scipy import stats

# Planning values are H7 pilot estimates only; they are not pooled into H7-R.
H7_RANDOM_SLOPE_SD = 0.27926076653546605
H7_RESIDUAL_SD = 0.8371926490403577
H7_OBSERVED_BETA_ABS = 0.20711715773986342


def power(M:int,nbar:float,beta_abs:float,alpha=.05,se_inflation=1.0):
    v = H7_RANDOM_SLOPE_SD**2 + H7_RESIDUAL_SD**2/float(nbar)
    se = math.sqrt(v/M)*float(se_inflation)
    df=M-1
    crit=stats.t.ppf(alpha,df)
    ncp=-abs(beta_abs)/se
    p=float(stats.nct.cdf(crit,df,ncp))
    return {"power":p,"approx_se":se,"df":df,"ncp":ncp,"critical_t":float(crit)}


def minimum_markets(nbar,beta_abs,target_power,se_inflation=1.0,max_markets=250):
    for M in range(8,max_markets+1):
        if power(M,nbar,beta_abs,se_inflation=se_inflation)["power"]>=target_power:
            return M
    return None


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="h7r_power_plan.json")
    a=ap.parse_args()

    effects=[0.15,0.18,H7_OBSERVED_BETA_ABS]
    nvals=[6,8,10,12]
    table=[]
    for b in effects:
        for n in nvals:
            table.append({
                "beta_abs":b,
                "avg_pairs_per_market":n,
                "M_for_80pct":minimum_markets(n,b,.80),
                "M_for_90pct":minimum_markets(n,b,.90),
                "M_for_90pct_with_15pct_SE_inflation":minimum_markets(n,b,.90,1.15),
            })

    recommended={
        "minimum_distinct_markets":50,
        "minimum_eligible_pairs":400,
        "planning_average_pairs_per_market":8,
        "primary_planning_effect_abs":0.18,
        "conservative_effect_abs":0.15,
        "power_at_beta_0_18":power(50,8,.18),
        "power_at_beta_0_15":power(50,8,.15),
        "power_at_H7_observed_beta":power(50,8,H7_OBSERVED_BETA_ABS),
        "rationale":(
            "50 markets / 400 pairs gives about 92% one-sided power for beta=-0.18 "
            "and about 82% for beta=-0.15 under the H7 pilot variance components. "
            "This is a planning approximation; the blinded H7-R protocol must not "
            "stop based on the observed coefficient."
        )
    }

    ans={
        "method":"noncentral-t planning approximation for market-random-slope model",
        "alpha_one_sided":.05,
        "pilot_variance_components":{
            "random_slope_sd":H7_RANDOM_SLOPE_SD,
            "residual_sd":H7_RESIDUAL_SD,
            "observed_beta_abs":H7_OBSERVED_BETA_ABS,
        },
        "formula":"SE ~= sqrt((tau_beta^2 + sigma^2/nbar)/M); power=P[T_{M-1,ncp} < t_alpha]",
        "table":table,
        "recommended_design":recommended,
        "warning":"Pilot estimates are uncertain; power is approximate, not a guarantee.",
    }
    open(a.out,"w",encoding="utf-8").write(json.dumps(ans,indent=2))
    print(json.dumps(ans,indent=2))


if __name__=="__main__":
    main()
