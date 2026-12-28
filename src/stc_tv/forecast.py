"""Daily watch-time forecasting, judged by rolling-origin backtests against simple baselines.

A model is only worth using if it beats "same as last week". Missing calendar days are
filled by time interpolation so models can be fitted, but forecasts are scored only on
days that were actually observed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd

SEASON = 7  # daily data: the natural cycle is the week

Forecaster = Callable[[pd.Series, int], np.ndarray]


def daily_from_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    """Hours per day, weekends included. The T2 file is the same sum with weekends removed."""
    hours = sessions.groupby("date")["duration_seconds"].sum() / 3600
    return hours.rename("hours").reset_index()


def to_calendar(daily: pd.DataFrame) -> pd.DataFrame:
    """Reindex to every calendar day. `observed` marks real values."""
    s = daily.set_index("date")["hours"].asfreq("D")
    out = pd.DataFrame({"hours": s, "observed": s.notna()})
    out["hours_filled"] = s.interpolate(method="time").bfill().ffill()
    return out


def naive(history: pd.Series, h: int) -> np.ndarray:
    return np.repeat(history.iloc[-1], h)


def seasonal_naive(history: pd.Series, h: int) -> np.ndarray:
    last_week = history.iloc[-SEASON:].to_numpy()
    return np.resize(last_week, h)


def mean_of_last_4_weeks(history: pd.Series, h: int) -> np.ndarray:
    return np.repeat(history.iloc[-4 * SEASON :].mean(), h)


def holt_winters(history: pd.Series, h: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            history.to_numpy(), trend="add", damped_trend=True, seasonal="add", seasonal_periods=SEASON
        ).fit(optimized=True)
    return fit.forecast(h)


def sarima(history: pd.Series, h: int) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(history.to_numpy(), order=(1, 0, 1), seasonal_order=(1, 0, 1, SEASON), trend="c").fit(
            disp=False
        )
    return fit.forecast(h)


MODELS: dict[str, Forecaster] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "mean_4_weeks": mean_of_last_4_weeks,
    "holt_winters": holt_winters,
    "sarima_101_101_7": sarima,
}


def backtest(
    daily: pd.DataFrame,
    horizon: int = 7,
    folds: int = 4,
    min_train: int = 4 * SEASON,
    models: dict[str, Forecaster] | None = None,
) -> pd.DataFrame:
    """Rolling-origin evaluation: train on everything before each cut, forecast `horizon` days."""
    models = models or MODELS
    cal = to_calendar(daily)
    n = len(cal)
    cuts = [n - horizon * (k + 1) for k in reversed(range(folds))]
    cuts = [c for c in cuts if c >= min_train]
    if not cuts:
        raise ValueError(f"Need at least {min_train + horizon} days; got {n}.")

    rows = []
    for cut in cuts:
        history = cal["hours_filled"].iloc[:cut]
        test = cal.iloc[cut : cut + horizon]
        mask = test["observed"].to_numpy()
        if not mask.any():
            continue
        actual = test["hours"].to_numpy()[mask]
        for name, model in models.items():
            pred = np.asarray(model(history, horizon))[mask]
            err = pred - actual
            rows.append(
                {
                    "model": name,
                    "cut": cal.index[cut].date(),
                    "days_scored": int(mask.sum()),
                    "mae": float(np.abs(err).mean()),
                    "mape": float(np.abs(err / actual).mean() * 100),
                    "bias": float(err.mean()),
                }
            )
    return pd.DataFrame(rows)


def leaderboard(results: pd.DataFrame) -> pd.DataFrame:
    board = (
        results.groupby("model")
        .apply(lambda g: pd.Series({"mae": np.average(g["mae"], weights=g["days_scored"]),
                                    "mape": np.average(g["mape"], weights=g["days_scored"]),
                                    "bias": np.average(g["bias"], weights=g["days_scored"])}),
               include_groups=False)
        .sort_values("mae")
        .reset_index()
    )
    base = board.loc[board["model"] == "seasonal_naive", "mae"]
    if len(base):
        board["skill_vs_seasonal_naive"] = 1 - board["mae"] / base.iloc[0]
    return board


def trend_test(daily: pd.DataFrame) -> dict[str, float]:
    """Is there a real downward trend? Weekly means (observed days only) regressed on time."""
    from scipy import stats

    s = daily.set_index("date")["hours"]
    weekly = s.resample("W").mean().dropna()
    x = np.arange(len(weekly))
    res = stats.linregress(x, weekly.to_numpy())
    return {
        "weeks": len(weekly),
        "slope_hours_per_week": float(res.slope),
        "p_value": float(res.pvalue),
        "r_squared": float(res.rvalue**2),
    }


def adf(daily: pd.DataFrame) -> dict[str, float]:
    """Augmented Dickey-Fuller on the gap-filled series (the original notebook printed data values here)."""
    from statsmodels.tsa.stattools import adfuller

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        res = adfuller(to_calendar(daily)["hours_filled"], autolag="AIC")
    stat, p, lags, nobs, crit = res[0], res[1], res[2], res[3], res[4]
    return {"adf_statistic": float(stat), "p_value": float(p), "lags": int(lags), "nobs": int(nobs),
            **{f"critical_{k}": float(v) for k, v in crit.items()}}
