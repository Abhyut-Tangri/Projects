import numpy as np
import pandas as pd
import pytest

from src import metrics as m


def test_constant_return_has_zero_vol_and_no_drawdown():
    r = pd.DataFrame({"A": [0.01] * 50})
    assert m.annualized_volatility(r)["A"] == pytest.approx(0, abs=1e-12)
    assert m.max_drawdown(r)["A"] == 0
    assert m.annualized_return(r)["A"] == pytest.approx(0.01 * 252)


def test_known_drawdown():
    prices = pd.DataFrame({"A": [100, 120, 60, 90]})
    r = m.daily_returns(prices)
    assert m.max_drawdown(r)["A"] == pytest.approx(-0.5)  # 120 -> 60


def test_known_volatility():
    r = pd.DataFrame({"A": [0.01, -0.01] * 10})
    expected = r["A"].std() * np.sqrt(252)
    assert m.annualized_volatility(r)["A"] == pytest.approx(expected)


def test_correlation_identical_and_opposite():
    x = pd.Series(np.random.default_rng(0).normal(size=100))
    c = m.correlations(pd.DataFrame({"A": x, "B": x, "C": -x}))
    assert c.loc["A", "B"] == pytest.approx(1.0)
    assert c.loc["A", "C"] == pytest.approx(-1.0)


def test_portfolio_is_average_and_summary_shape():
    r = pd.DataFrame({"A": [0.02, 0.0], "B": [0.0, 0.02]})
    assert list(m.with_portfolio(r)["Portfolio"]) == [0.01, 0.01]
    assert list(m.summary_table(m.with_portfolio(r)).columns) == ["Return", "Volatility", "Sharpe", "Max Drawdown"]


def test_custom_weights_are_rescaled():
    r = pd.DataFrame({"A": [0.10, 0.10], "B": [0.0, 0.0]})
    p = m.with_portfolio(r, {"A": 3, "B": 1})["Portfolio"]  # 75% A, 25% B
    assert list(p) == pytest.approx([0.075, 0.075])
    with pytest.raises(ValueError):
        m.with_portfolio(r, {"A": 0, "B": 0})


def test_risk_free_lowers_sharpe():
    r = pd.DataFrame({"A": [0.01, -0.005, 0.02, 0.0] * 10})
    assert m.summary_table(r, risk_free=0.05)["Sharpe"]["A"] < m.summary_table(r)["Sharpe"]["A"]
