def test_strict_common_equity_guards():
    import vpsh.h6_prospective as hp
    assert hp._symbol_exclusion_reason("CANADA", "ENB-PY.TO", {}) == "canada_preferred_share_symbol"
    assert hp._symbol_exclusion_reason("BRAZIL", "BBDC4.SA", {}) == "brazil_preferred_share_symbol"
    assert hp._symbol_exclusion_reason("BRAZIL", "SANB11.SA", {}) == "brazil_unit_symbol"
    assert hp._symbol_exclusion_reason("BRAZIL", "AAPL34.SA", {}) == "brazil_bdr_symbol"
    assert hp._symbol_exclusion_reason("THAILAND", "DELTA-R.BK", {}) == "thailand_nvdr_symbol"
    assert hp._symbol_exclusion_reason("THAILAND", "KTB-F.BK", {}) == "thailand_foreign_share_symbol"
    assert hp._symbol_exclusion_reason("THAILAND", "KTB-P.BK", {}) == "thailand_preferred_share_symbol"


def test_h7_unblind_has_no_underpowered_override():
    import inspect
    from vpsh.h7_prospective import unblind_protocol
    assert "allow_underpowered_final" not in inspect.signature(unblind_protocol).parameters
