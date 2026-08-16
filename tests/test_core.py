import numpy as np
import pandas as pd
from vpsh.native import ridge_operator,rogers_satchell
from vpsh.operators import factorize_horizons
from vpsh.hysteresis import matched_hysteresis_area


def test_ridge_operator_orientation():
    rng=np.random.default_rng(1); W,N=500,6
    A=np.zeros((N,N)); A[0,1]=0.25; A[2,4]=-0.20; A[5,0]=0.15
    X=rng.normal(size=(W,N)).astype(np.float32)
    Y=(X@A.T+0.02*rng.normal(size=(W,N))).astype(np.float32)
    Ah=ridge_operator(X,Y,1e-3*W,prefer_cuda=False)
    assert np.linalg.norm(Ah-A)/np.linalg.norm(A)<0.15


def test_factorization_recovers_common_geometry():
    rng=np.random.default_rng(2); B=rng.normal(size=(8,8)); np.fill_diagonal(B,0); B=B/np.linalg.norm(B)
    g=np.array([1.0,0.7,0.4,0.2])
    ops=[(a*B+0.01*rng.normal(size=B.shape)).astype(np.float32) for a in g]
    Bh,gh,frac=factorize_horizons(ops)
    assert abs(np.vdot(Bh,B))>0.98
    assert frac>0.95
    assert np.corrcoef(np.abs(gh),g)[0,1]>0.98


def test_hysteresis_area_positive_when_post_branch_above_pre():
    S=np.array([0.,1.,2.,3.]); pre=np.array([0.,.1,.2,.4]); post=np.array([.2,.4,.6,.8])
    area,gap,span=matched_hysteresis_area(S,pre,S,post)
    assert area>0 and gap>0 and span>0


def test_rs_scale_invariance():
    o=np.array([[100.,50.]],dtype=np.float32); h=np.array([[105.,51.]],dtype=np.float32); l=np.array([[98.,48.]],dtype=np.float32); c=np.array([[103.,49.]],dtype=np.float32)
    a=rogers_satchell(o,h,l,c,prefer_cuda=False)
    b=rogers_satchell(10*o,10*h,10*l,10*c,prefer_cuda=False)
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)


def test_h4_censoring_preserves_lower_bound_and_sign_test():
    from vpsh.hysteresis import aggregate_h4
    # Six US-like events: tau_B is not point observed through 504 sessions,
    # but every finite tau_V is below the censoring bound, so tau_B > tau_V
    # is identified without inventing tau_B=505.
    tau_v=np.array([11.,17.,16.,12.,6.,8.])
    df=pd.DataFrame({
        "H_mean_gap":np.full(6,0.25),
        "tau_gap_sessions":np.full(6,np.nan),
        "tau_B_observed":np.zeros(6,dtype=bool),
        "tau_B_right_censored":np.ones(6,dtype=bool),
        "tau_B_lower_bound_sessions":np.full(6,504.),
        "tau_V_sessions":tau_v,
        "tau_gap_lower_bound_sessions":504.-tau_v,
        "tau_order_identified":np.ones(6,dtype=bool),
        "tau_B_gt_tau_V_identified":np.ones(6,dtype=bool),
    })
    h4=aggregate_h4(df)
    assert np.isnan(h4["median_tau_gap_sessions"])
    assert np.isnan(h4["wilcoxon_tau_gap_greater_p"])
    assert h4["tau_B_observed_fraction"]==0.0
    assert h4["tau_B_right_censored_fraction"]==1.0
    assert h4["n_tau_order_identified"]==6
    assert h4["fraction_tauB_gt_tauV_identified"]==1.0
    assert h4["median_tau_gap_lower_bound_sessions"]==492.5
    assert h4["sign_tau_gap_greater_p"]==0.015625
