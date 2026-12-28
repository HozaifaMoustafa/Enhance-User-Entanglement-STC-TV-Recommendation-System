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
    "Agents of .H.I.E.L.D.": "Agents of S.H.I.E.L.D.",
    "Littlest Pet hop (T)": "Littlest Pet Shop (T)",
    "American Horror tory": "American Horror Story",
    "Black ails": "Black Sails",
    "The train": "The Strain",
    "XIII: The eries": "XIII: The Series",
    "The hannara Chronicles": "The Shannara Chronicles",
    "Police tory": "Police Story",
    "The corpion King : Rise Of A Warrior": "The Scorpion King : Rise Of A Warrior",
    "The Hobbit: The Desolation Of maug": "The Hobbit: The Desolation Of Smaug",
    "Seventh on": "Seventh Son",
    "Empire tate": "Empire State",
    "Going in tyle": "Going in Style",
    "Blue treak": "Blue Streak",
    "22 Jump treet": "22 Jump Street",
    "The ocial Network": "The Social Network",
    "Alvin and the Chipmunks: The queakquel": "Alvin and the Chipmunks: The Squeakquel",
    "Tom And Jerry: anta's Little Helpers": "Tom And Jerry: Santa's Little Helpers",
    "If I tay": "If I Stay",
    "Street Dance All tars": "Street Dance All Stars",
    "The pongeBob Movie: ponge Out of Water": "The SpongeBob Movie: Sponge Out of Water",
    "The pongeBob quarePants Movie": "The SpongeBob SquarePants Movie",
    "XXX: tate of The Union": "XXX: State of The Union",
    "Rogue One: A tar Wars tory": "Rogue One: A Star Wars Story",
    "Prince of Persia: The ands of Time": "Prince of Persia: The Sands of Time",
    "Morning tar": "Morning Star",
    "Toy tory": "Toy Story",
    "The House on Pine treet": "The House on Pine Street",
    "King Arthur: Legend of the word": "King Arthur: Legend of the Sword",
    "Lego cooby-Doo! Blowout Beach Bash": "Lego Scooby-Doo! Blowout Beach Bash",
    "Into the torm": "Into the Storm",
    "Big Mommas: Like Father Like on": "Big Mommas: Like Father Like Son",
    "Ghost in the hell": "Ghost in the Shell",
    "Northern oul": "Northern Soul",
    "Lego DC uper Hero Girls: Brain Drain": "Lego DC Super Hero Girls: Brain Drain",
    "Lego DC Comics uper Heroes: The Flash": "Lego DC Comics Super Heroes: The Flash",
    "The Greatest howman": "The Greatest Showman",
    "Scooby Doo! haggy's howdown": "Scooby Doo! Shaggy's Showdown",
    "I Am Not a erial Killer": "I Am Not a Serial Killer",
    "Please tand By": "Please Stand By",
    "Despite the Falling now": "Despite the Falling Snow",
    "Always hine": "Always Shine",
    "Friday The th": "Friday The 13th",
    "Piranha DD": "Piranha 3DD",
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
