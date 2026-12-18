"""Descriptive and diagnostic tables. Every table reports users, sessions and hours,
plus per-user rates, because totals alone hide who is doing the watching."""

from __future__ import annotations

import pandas as pd

from .clean import title_key


def summarize(df: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    out = (
        df.groupby(by, observed=True)
        .agg(users=("user_id", "nunique"), sessions=("user_id", "size"), seconds=("duration_seconds", "sum"))
        .reset_index()
    )
    out["hours"] = out.pop("seconds") / 3600
    out["hours_per_user"] = out["hours"] / out["users"]
    out["sessions_per_user"] = out["sessions"] / out["users"]
    out["minutes_per_session"] = out["hours"] * 60 / out["sessions"]
    out["hours_share"] = out["hours"] / out["hours"].sum()
    return out


def top_titles(df: pd.DataFrame, n: int = 10, by: str = "hours") -> pd.DataFrame:
    """Top titles at show level (episodes rolled up into their series)."""
    frame = df.assign(title=title_key(df))
    return summarize(frame, ["title", "program_class"]).nlargest(n, by).reset_index(drop=True)


def hd_mix(df: pd.DataFrame) -> pd.DataFrame:
    """HD share of sessions and hours inside each programme class."""
    table = summarize(df, ["program_class", "hd"])
    totals = table.groupby("program_class", observed=True)[["sessions", "hours"]].transform("sum")
    table["sessions_share_in_class"] = table["sessions"] / totals["sessions"]
    table["hours_share_in_class"] = table["hours"] / totals["hours"]
    return table


def monthly_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly active users and hours, with the number of days observed in each month."""
    frame = df.assign(month=df["date"].dt.to_period("M"))
    out = summarize(frame, "month")
    out["days_observed"] = frame.groupby("month")["date"].nunique().values
    out["hours_per_day"] = out["hours"] / out["days_observed"]
    return out


def genre_table(df: pd.DataFrame) -> pd.DataFrame:
    return summarize(df, "genre").sort_values("hours", ascending=False).reset_index(drop=True)
