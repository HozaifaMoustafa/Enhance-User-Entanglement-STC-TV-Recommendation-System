"""results/dashboard.json: the numbers behind the interactive dashboard on the portfolio.

Aggregates only. A title or genre needs MIN_VIEWERS viewers to appear at all, a monthly
value needs MIN_CELL, and a "watched next" pair needs MIN_CELL viewers in common.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import clean, forecast, recommend

MIN_VIEWERS = 100
MIN_CELL = 10
CLASSES = {"movies": "MOVIE", "series": "SERIES/EPISODES"}
LENGTHS = {"1–5 min": 5, "5–15 min": 15, "15–30 min": 30, "30–60 min": 60, "Over 1 hour": np.inf}


def _monthly(frame: pd.DataFrame, by: str, months: pd.PeriodIndex) -> dict:
    """Hours per month for each group, with None where fewer than MIN_CELL viewers watched."""
    g = frame.groupby([by, "month"], observed=True).agg(h=("hours", "sum"), u=("user_id", "nunique"))
    table = g["h"].where(g["u"] >= MIN_CELL).unstack("month").reindex(columns=months)
    return {k: [None if pd.isna(v) else round(float(v), 1) for v in row] for k, row in zip(table.index, table.to_numpy())}


def build(raw: pd.DataFrame) -> dict:
    w = clean.split_sessions(raw)["watched"]
    w["genre"] = w["genre"].astype(object).replace("NOT_DEFINED_IN_UMS", "Not labelled")
    w = w.assign(title=clean.title_key(w), hours=w["duration_seconds"] / 3600, month=w["date"].dt.to_period("M"),
                 cls=w["is_series"].map({False: "movies", True: "series"}))
    months = pd.period_range(w["month"].min(), w["month"].max(), freq="M")
    position = w["month"].map({m: i for i, m in enumerate(months)}).astype(int)
    out: dict = {"months": [str(m) for m in months], "minViewers": MIN_VIEWERS, "minCell": MIN_CELL,
                 "sessionsTotal": len(w)}

    days = pd.date_range(w["date"].min(), w["date"].max())
    daily = w.pivot_table(index="date", columns="cls", values="hours", aggfunc="sum").reindex(days)
    seen = daily.notna().any(axis=1)
    out["start"] = str(days[0].date())
    out["daily"] = {c: [round(float(v), 1) if ok else None for v, ok in zip(daily[c].fillna(0), seen)] for c in CLASSES}

    # Distinct viewers can't be added up across months, so every month range is counted.
    out["viewers"] = {}
    for c in ("all", *CLASSES):
        part = w if c == "all" else w[w["cls"] == c]
        sets = [set(part.loc[position[part.index] == i, "user_id"]) for i in range(len(months))]
        rows = []
        for i in range(len(months)):
            union: set = set()
            row = []
            for j in range(i, len(months)):
                union |= sets[j]
                row.append(len(union))
            rows.append(row)
        out["viewers"][c] = rows

    bucket = pd.cut(w["duration_seconds"] / 60, [0, *LENGTHS.values()], labels=list(LENGTHS), right=False)
    out["lengthLabels"] = list(LENGTHS)
    out["lengths"], out["hdHours"], out["genres"] = {}, {}, {}
    genre_viewers = w.groupby("genre")["user_id"].nunique()
    for c in CLASSES:
        part = w[w["cls"] == c]
        counts = pd.crosstab(part["month"], bucket[part.index]).reindex(index=months, columns=list(LENGTHS), fill_value=0)
        out["lengths"][c] = counts.to_numpy().tolist()
        hd = part[part["hd"] == 1].groupby("month")["hours"].sum().reindex(months, fill_value=0)
        out["hdHours"][c] = [round(float(v), 1) for v in hd]
        big = part[part["genre"].isin(genre_viewers[genre_viewers >= MIN_VIEWERS].index)]
        out["genres"][c] = _monthly(big, "genre", months)

    viewers = w.groupby("title")["user_id"].nunique()
    shown = viewers[viewers >= MIN_VIEWERS].index
    part = w[w["title"].isin(shown)]
    info = part.groupby("title").agg(cls=("cls", "first"), genre=("genre", "first"), sessions=("title", "size"),
                                     hours=("hours", "sum")).sort_values("hours", ascending=False)
    per_month = _monthly(part, "title", months)
    index = {t: i for i, t in enumerate(info.index)}
    nearest = _watched_next(w, list(info.index))
    out["titles"] = [
        {"t": t, "c": r.cls, "g": r.genre, "v": int(viewers[t]), "s": int(r.sessions), "h": round(float(r.hours), 1),
         "m": per_month[t], "next": [index[x] for x in nearest[t]]}
        for t, r in zip(info.index, info.itertuples())
    ]
    out["forecast"] = _forecast(w)
    return out


def _watched_next(w: pd.DataFrame, titles: list[str], n: int = 5) -> dict[str, list[str]]:
    knn = recommend.ItemKNN().fit(recommend.build_interactions(w))
    at = knn.inter.titles.get_indexer(titles)
    watched = (knn.inter.matrix[:, at] > 0).astype(np.int32)
    common = (watched.T @ watched).toarray()
    sim = np.asarray(knn.sim[at][:, at].todense()) if hasattr(knn.sim, "todense") else knn.sim[np.ix_(at, at)].copy()
    np.fill_diagonal(sim, 0)
    sim[common < MIN_CELL] = 0
    return {t: [titles[j] for j in np.argsort(-sim[i], kind="stable")[:n] if sim[i, j] > 0] for i, t in enumerate(titles)}


def _forecast(w: pd.DataFrame, weeks: int = 12) -> dict:
    """The last 12 weeks, each predicted by Holt-Winters from the days before it (as in the 7-day backtest)."""
    cal = forecast.to_calendar(forecast.daily_from_sessions(w))
    first = len(cal) - 7 * weeks
    predicted = [v for cut in range(first, len(cal), 7)
                 for v in np.asarray(forecast.MODELS["holt_winters"](cal["hours_filled"].iloc[:cut], 7))]
    test = cal.iloc[first:]
    actual = test["hours"].where(test["observed"])
    return {"start": str(test.index[0].date()),
            "actual": [None if pd.isna(v) else round(float(v), 1) for v in actual],
            "predicted": [round(float(v), 1) for v in predicted]}
