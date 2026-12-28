"""Findings derived from the recorded 2024 outputs (results/recorded_2024.json).

Only arithmetic on recorded numbers happens here: shares, ratios and differences.
No raw data is needed, and nothing is estimated. The recorded numbers were checked against the
original extracts in December 2026 and match.
"""

from __future__ import annotations

import json
from pathlib import Path

from .clean import fix_titles
import pandas as pd

RECORDED = Path(__file__).resolve().parents[2] / "results" / "recorded_2024.json"


def load_recorded(path: str | Path = RECORDED) -> dict:
    return json.loads(Path(path).read_text())


def findings(rec: dict) -> dict:
    t1, t2, t3 = rec["t1_viewing_sessions"], rec["t2_daily_watch_time"], rec["t3_ratings"]

    completeness = {
        "sessions_rows_loaded": t1["rows_loaded"],
        "sessions_max_source_id": t1["max_source_row_id"],
        "sessions_missing_share": 1 - t1["rows_loaded"] / t1["max_source_row_id"],
        "daily_days_observed": t2["rows"],
        "daily_days_in_range": t2["calendar_days_in_range"],
        "daily_missing_days": t2["calendar_days_in_range"] - t2["rows"],
    }

    by_class = {r["program_class"]: r for r in t1["by_class"]}
    mov, ser = by_class["MOVIE"], by_class["SERIES/EPISODES"]
    total_hours = mov["hours"] + ser["hours"]
    audience = {
        "movie_users": mov["users"],
        "series_users": ser["users"],
        "movie_hours_per_user": mov["hours"] / mov["users"],
        "series_hours_per_user": ser["hours"] / ser["users"],
        "series_hours_share": ser["hours"] / total_hours,
        "series_minutes_per_session": ser["hours"] * 60 / ser["sessions"],
        "movie_minutes_per_session": mov["hours"] * 60 / mov["sessions"],
    }

    def hd_share(rows: list[dict], key: str) -> float:
        d = {r["hd"]: r[key] for r in rows}
        return d[1] / (d[0] + d[1])

    hd = {
        "hd_share_of_sessions_all": hd_share(t1["by_hd_all"], "sessions"),
        "hd_share_of_sessions_movies": hd_share(t1["by_hd_movies"], "sessions"),
        "hd_share_of_sessions_series": hd_share(t1["by_hd_series"], "sessions"),
        "hd_share_of_hours_all": hd_share(t1["by_hd_all"], "hours"),
    }

    d = t1["duration_seconds"]
    sessions = {"median_session_seconds": d["median"], "p25_session_seconds": d["p25"],
                "longest_session_days": d["max"] / 86400}

    top = pd.DataFrame(t1["top10_by_hours_as_recorded"])
    top["title_fixed"] = fix_titles(top["title"].str.strip())
    merged = top.groupby("title_fixed", sort=False)["hours"].sum().sort_values(ascending=False)
    top10 = {
        "duplicate_rows_in_top10": int(top["title_fixed"].duplicated().sum()),
        "merged_ranking_hours": merged.round(2).to_dict(),
    }

    true_series_rows = ser["sessions"]
    misclass = {
        "series_rows_by_class_column": true_series_rows,
        "series_rows_by_Ep_substring": t3["rows_flagged_series_by_Ep_substring"],
        "episode_rows_counted_as_movies": true_series_rows - t3["rows_flagged_series_by_Ep_substring"],
        "share_of_movie_rows_that_are_episodes": (true_series_rows - t3["rows_flagged_series_by_Ep_substring"])
        / t3["rows_flagged_movie_by_Ep_substring"],
        "recorded_top5_movies_all_paw_patrol_episodes": all(
            r["title"].startswith("PAW Patrol") for r in t3["top_movies_as_recorded"]
        ),
    }

    days_observed = t2["rows"]
    forecast = {
        "mean_hours_per_observed_day": t2["hours_per_day"]["mean"],
        "jan_1_vs_median": t2["first_five_days"][0]["hours"] / t2["hours_per_day"]["median"],
        "monthly_totals": t2["monthly_total_hours"],
        "avg_days_per_month_if_even": days_observed / 4,
        "note": "Days observed per month were not recorded, so monthly totals cannot be turned into daily rates.",
    }

    return {"completeness": completeness, "audience": audience, "hd": hd, "sessions": sessions,
            "top10": top10, "classification": misclass, "forecast_inputs": forecast}


if __name__ == "__main__":
    print(json.dumps(findings(load_recorded()), indent=2, default=str))
