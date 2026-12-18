"""SYNTHETIC test data. Not STC data, and never used for any reported number.

Shaped like the real extracts (same columns, Excel serial dates, a row-id column) so the
loaders and models can be tested end to end. Viewers belong to taste groups, so a working
recommender should beat popularity on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1899-12-30")


def _serial(dates: pd.Series) -> np.ndarray:
    return (dates - EPOCH).dt.days.to_numpy()


def sessions(n_users: int = 300, n_days: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = {
        "kids": [f"Kids Movie {i}" for i in range(15)],
        "action": [f"Action Movie {i}" for i in range(15)],
        "drama": [f"Drama Series {i}" for i in range(10)],
    }
    genre = {"kids": "Animation", "action": "Action", "drama": "Drama"}
    start = pd.Timestamp("2018-01-01")
    rows = []
    for user in range(1, n_users + 1):
        g = list(groups)[user % 3]
        for _ in range(rng.integers(15, 40)):
            pool = groups[g] if rng.random() < 0.85 else groups[list(groups)[rng.integers(3)]]
            title = pool[rng.integers(len(pool))]
            is_series = title.startswith("Drama")
            day = start + pd.Timedelta(days=int(rng.integers(n_days)))
            rows.append({
                "date": day, "user_id_maped": user,
                "program_name": f"{title} " if rng.random() < 0.1 else title,  # stray trailing spaces
                "duration_seconds": int(rng.lognormal(6.5, 1.3)) + 2,
                "program_class": "SERIES/EPISODES" if is_series else "MOVIE",
                "season": 1 if is_series else 0, "episode": int(rng.integers(1, 30)) if is_series else 0,
                "program_desc": f"{genre[g]} {title}", "program_genre": genre[g] if title in groups[g] else "Comedy",
                "series_title": int(is_series), "hd": int(rng.random() < (0.2 if is_series else 0.7)),
                "original_name": title,
            })
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df.insert(0, "Column1", np.arange(1, len(df) + 1))
    df["date_"] = _serial(df.pop("date"))
    return df


def daily(n_days: int = 120, missing: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_days, freq="D")
    weekly = np.array([40, 0, -20, -30, 10, 60, 50])[dates.day_of_week]
    hours = 800 + weekly + rng.normal(0, 25, n_days)
    keep = np.sort(rng.choice(n_days, n_days - missing, replace=False))
    return pd.DataFrame({"Unnamed: 0": np.arange(len(keep)), "date_": dates[keep],
                         "Total_watch_time_in_houres": hours[keep]})


def ratings(seed: int = 0) -> pd.DataFrame:
    s = sessions(seed=seed)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"Unnamed: 0": np.arange(len(s)), "user_id_maped": s["user_id_maped"],
                         "program_name": s["program_name"], "rating": rng.integers(1, 5, len(s)),
                         "date_": EPOCH + pd.to_timedelta(s["date_"], unit="D"), "program_genre": s["program_genre"]})
