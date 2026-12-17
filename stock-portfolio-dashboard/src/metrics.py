"""Portfolio metrics. Every function takes a prices (or returns) DataFrame, one column per stock."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252  # trading days in a year, used to annualize


def daily_returns(prices):
    """Percent change from one day to the next."""
    return prices.pct_change().dropna()


def with_portfolio(returns):
    """Add an equal-weight 'Portfolio' column (average of all stocks each day)."""
    out = returns.copy()
    out["Portfolio"] = returns.mean(axis=1)
    return out


def cumulative_growth(returns):
    """Value of $1 invested at the start."""
    return (1 + returns).cumprod()


def annualized_return(returns):
    """Average daily return scaled to a year."""
    return returns.mean() * TRADING_DAYS


def annualized_volatility(returns):
    """Volatility = how much returns swing (std dev), scaled to a year."""
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns, risk_free=0.0):
    """Return earned per unit of risk (higher is better)."""
    return (annualized_return(returns) - risk_free) / annualized_volatility(returns)


def rolling_volatility(returns, window=30):
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def drawdowns(returns):
    """How far each stock is below its previous peak (0 = at a high, -0.3 = 30% down)."""
    growth = cumulative_growth(returns)
    return growth / growth.cummax() - 1


def max_drawdown(returns):
    return drawdowns(returns).min()


def correlations(returns):
    """-1..1: how closely stocks move together (1 = identical, 0 = unrelated)."""
    return returns.corr()


def summary_table(returns):
    """One row per stock: the risk/return numbers shown on the dashboard."""
    return pd.DataFrame(
        {
            "Return": annualized_return(returns),
            "Volatility": annualized_volatility(returns),
            "Sharpe": sharpe_ratio(returns),
            "Max Drawdown": max_drawdown(returns),
        }
    )
