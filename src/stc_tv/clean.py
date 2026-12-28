"""Session-level cleaning rules, kept in one place so every number uses the same ones."""

from __future__ import annotations

import pandas as pd

# A session shorter than this is browsing, not watching. In the 2024 extract the median
# session was 119 seconds and a quarter were under 52 seconds.
MIN_WATCH_SECONDS = 60

# One session longer than this is a device left on. The 2024 extract had a 17-day session.
MAX_SESSION_SECONDS = 6 * 3600

# English titles in the extract lost a word-initial capital S ("The murfs", "100 treets").
# Fixes are listed explicitly instead of guessed, so each one can be checked.
KNOWN_TITLE_FIXES = {
    "100 treets": "100 Streets",
    "The murfs": "The Smurfs",
    "The Amazing pider-Man": "The Amazing Spider-Man",
    "A tory and a Proverb": "A Story and a Proverb",
    "SpongeBob quarePants": "SpongeBob SquarePants",
    "Shimmer And hine": "Shimmer and Shine",
    "Littlest Pet hop": "Littlest Pet Shop",
    "The hape of Water": "The Shape of Water",
    "An Inconvenient equel: Truth to Power": "An Inconvenient Sequel: Truth to Power",
}


def fix_titles(titles: pd.Series) -> pd.Series:
    return titles.replace(KNOWN_TITLE_FIXES)


# The same viewer, day, title and length to the second is one event logged again, not a new
# viewing: one title repeats up to 700 times for one viewer in one day. Nearly all are movies
# with ~90-second plays, which looks like a trailer on a loop.
REPEAT_KEY = ["user_id", "date", "program_name", "season", "episode", "hd", "duration_seconds"]


def split_sessions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return watched sessions plus the ones set aside, with the reason."""
    repeat = df.duplicated(REPEAT_KEY)
    too_short = ~repeat & (df["duration_seconds"] < MIN_WATCH_SECONDS)
    too_long = ~repeat & (df["duration_seconds"] > MAX_SESSION_SECONDS)
    return {
        "watched": df[~repeat & ~too_short & ~too_long].copy(),
        "repeats": df[repeat].copy(),
        "browsing": df[too_short].copy(),
        "outliers": df[too_long].copy(),
    }


def cleaning_report(df: pd.DataFrame) -> dict[str, float]:
    parts = split_sessions(df)
    n = len(df)
    return {
        "sessions": n,
        "watched_sessions": len(parts["watched"]),
        "browsing_share": len(parts["browsing"]) / n if n else 0.0,
        "repeat_sessions": len(parts["repeats"]),
        "outlier_sessions": len(parts["outliers"]),
        "outlier_hours": parts["outliers"]["duration_seconds"].sum() / 3600,
        "outlier_hours_share": parts["outliers"]["duration_seconds"].sum() / df["duration_seconds"].sum() if n else 0.0,
    }


def title_key(df: pd.DataFrame) -> pd.Series:
    """Show-level title: a series is one title, not one title per episode."""
    key = df["show_name"].where(df["is_series"], df["program_name"])
    return fix_titles(key)
