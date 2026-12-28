"""Turn a real run into results/real_extract.json: aggregates only, safe to publish.

No viewer-level rows leave this module, and any title or group with fewer than
MIN_VIEWERS viewers is left out.
"""

from __future__ import annotations

import pandas as pd

from . import analysis, clean, forecast, recommend
from .load import Loaded

MIN_VIEWERS = 100


def _records(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    df = df.copy()
    for col in df.columns:
        if isinstance(df[col].dtype, (pd.PeriodDtype, pd.CategoricalDtype)) or df[col].dtype == object:
            df[col] = df[col].astype(str)
    return df.round(digits).to_dict(orient="records")


def build(sessions: Loaded, daily: Loaded, ratings: Loaded) -> dict:
    raw = sessions.data
    watched = clean.split_sessions(raw)["watched"]
    series = watched[watched["is_series"]]
    has_hd = series.groupby(["show_name", "season", "episode"])["hd"].transform("max") == 1

    full = forecast.daily_from_sessions(watched)
    t2 = daily.data.merge(forecast.daily_from_sessions(raw), on="date", suffixes=("_t2", "_t1"))
    year_2018 = full[full["date"] >= "2018-01-01"]
    boards = {}
    for horizon, folds in ((7, 12), (28, 6)):
        res = forecast.backtest(full, horizon=horizon, folds=folds)
        boards[f"{horizon}_days"] = {"folds": folds, "leaderboard": _records(forecast.leaderboard(res))}

    windows = recommend.evaluate_windows(watched)
    knn = recommend.ItemKNN().fit(recommend.build_interactions(watched))
    titles = analysis.top_titles(watched, 40)
    ranges = recommend.rating_duration_ranges(raw, ratings.data)
    monthly = analysis.monthly_activity(watched)[["month", "users", "hours", "days_observed", "hours_per_day"]]

    return {
        "_about": "Aggregates from a run on the original extracts (python -m stc_tv run). No viewer-level data. "
                  f"Titles with fewer than {MIN_VIEWERS} viewers are left out.",
        "data_notes": {"sessions": sessions.notes, "daily": daily.notes, "ratings": ratings.notes},
        "viewers": int(raw["user_id"].nunique()),
        "t2_equals_t1_daily_sum": bool((t2["hours_t2"] - t2["hours_t1"]).abs().max() < 1e-6),
        "cleaning": clean.cleaning_report(raw),
        "by_class_raw": _records(analysis.summarize(raw, "program_class")),
        "by_class": _records(analysis.summarize(watched, "program_class")),
        "hd_mix": _records(analysis.hd_mix(watched)),
        "series_hd": {
            "hours_share_of_episodes_never_seen_in_hd":
                float(series.loc[~has_hd, "duration_seconds"].sum() / series["duration_seconds"].sum()),
            "hd_hours_share_where_the_episode_exists_in_hd":
                float(series.loc[has_hd & series["hd"].eq(1), "duration_seconds"].sum()
                      / series.loc[has_hd, "duration_seconds"].sum()),
        },
        "top_titles": _records(titles[titles["users"] >= MIN_VIEWERS].head(15)),
        "monthly": _records(monthly, 1),
        "trend_2018": forecast.trend_test(year_2018),
        "forecast": boards,
        "recommender_windows": _records(windows),
        "recommender_mean": _records(windows.drop(columns="test_end").groupby("model").mean().reset_index()),
        "watched_moana_watch_next": [t for t, _ in recommend.similar_titles(knn, "Moana", 5)]
        if "Moana" in knn.inter.titles else [],
        "rating_is_session_length": None if ranges is None else _records(ranges),
    }
