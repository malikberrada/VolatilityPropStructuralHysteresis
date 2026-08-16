from __future__ import annotations
import numpy as np
import pandas as pd


def corrected_recovery_age_sessions(index: pd.DatetimeIndex, recovery_confirm_date, next_peak_date) -> int:
    idx=pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx=idx.tz_localize(None)
    rc=pd.Timestamp(recovery_confirm_date)
    npk=pd.Timestamp(next_peak_date)
    a=idx.get_indexer([rc])
    b=idx.get_indexer([npk])
    if a[0] < 0 or b[0] < 0:
        raise ValueError("recovery confirmation or next peak not on market session index")
    age=int(b[0]-a[0])
    if age < 0:
        raise ValueError("next shock precedes recovery confirmation")
    return age


def apply_corrected_age(pairs: pd.DataFrame, session_index: pd.DatetimeIndex) -> pd.DataFrame:
    """H7-R only. Never use this to overwrite locked H7 artifacts."""
    need={"recovery_confirm_date","next_peak_date"}
    miss=need-set(pairs.columns)
    if miss:
        raise KeyError(f"missing columns: {sorted(miss)}")
    x=pairs.copy()
    ages=[
        corrected_recovery_age_sessions(session_index, r.recovery_confirm_date, r.next_peak_date)
        for r in x.itertuples(index=False)
    ]
    x["sessions_recovery_confirm_to_next_peak"]=ages
    x["log1p_sessions_recovery_confirm_to_next_peak"]=np.log1p(np.asarray(ages,float))
    return x


def semantic_selftest() -> dict:
    idx=pd.bdate_range("2020-01-01",periods=300)
    # An 84-session trailing block ending at confirmation position 164 has midpoint 122.
    confirm_pos=164
    next_pos=220
    start=confirm_pos+1-84
    end=confirm_pos
    midpoint=(start+end)//2
    old_age=next_pos-midpoint
    correct_age=next_pos-confirm_pos
    assert old_age-correct_age==42
    got=corrected_recovery_age_sessions(idx,idx[confirm_pos],idx[next_pos])
    assert got==correct_age
    return {
        "pass":True,
        "old_midpoint_age":old_age,
        "correct_recovery_confirmation_age":correct_age,
        "difference_sessions":old_age-correct_age,
    }


if __name__=="__main__":
    import json
    print(json.dumps(semantic_selftest(),indent=2))
