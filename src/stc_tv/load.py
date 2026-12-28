"""Read the three STC TV extracts into typed, validated DataFrames.

The extracts were delivered as three .xlsb files, but two of them (T2, T3) are really .xlsx
inside, so the format is read from the content, not the name. CSV and Parquet copies load
the same way. Every loader returns the data plus a list of audit notes, so data
problems are reported instead of silently fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import pandas as pd

# Excel's hard row limit (2**20 rows, minus the header). An export that stops exactly
# here has almost certainly been cut off.
EXCEL_MAX_DATA_ROWS = 1_048_575

# Excel stores dates as days since 1899-12-30 (the 1900 leap-year bug is built in).
EXCEL_EPOCH = pd.Timestamp("1899-12-30")

SESSION_COLUMNS = {
    "date_": "date",
    "user_id_maped": "user_id",
    "program_name": "program_name",
    "duration_seconds": "duration_seconds",
    "program_class": "program_class",
    "season": "season",
    "episode": "episode",
    "program_desc": "program_desc",
    "program_genre": "genre",
    "series_title": "series_title",
    "hd": "hd",
    "original_name": "show_name",
}

RATING_COLUMNS = {
    "user_id_maped": "user_id",
    "program_name": "program_name",
    "rating": "rating",
    "date_": "date",
    "program_genre": "genre",
}


@dataclass
class Loaded:
    data: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsb", ".xlsx", ".xls"}:
        # A buffer has no file name, so calamine detects the format from the content.
        return pd.read_excel(BytesIO(path.read_bytes()), engine="calamine")
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def excel_serial_to_datetime(values: pd.Series) -> pd.Series:
    """Vectorised Excel serial date (with optional time fraction) to Timestamp."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().mean() > 0.99:
        return EXCEL_EPOCH + pd.to_timedelta(numeric, unit="D")
    return pd.to_datetime(values, errors="coerce")


def clean_title(values: pd.Series) -> pd.Series:
    """Trim and collapse whitespace. "Moana " and "Moana" are the same title."""
    return values.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()


def _drop_index_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """Drop spreadsheet row-number columns, keeping them for the truncation check."""
    candidates = [c for c in df.columns if str(c).startswith("Unnamed") or str(c) == "Column1"]
    row_ids = df[candidates[0]] if candidates else None
    return df.drop(columns=candidates), row_ids


def _truncation_notes(n_rows: int, row_ids: pd.Series | None) -> list[str]:
    notes = []
    if n_rows == EXCEL_MAX_DATA_ROWS:
        notes.append(
            f"Row count is exactly {EXCEL_MAX_DATA_ROWS:,}, Excel's row limit: rows were left out to fit."
        )
    if row_ids is not None and len(row_ids):
        ids = pd.to_numeric(row_ids, errors="coerce")
        max_id = int(ids.max())
        if max_id > n_rows:
            share = 1 - n_rows / max_id
            notes.append(
                f"Source row ids go up to {max_id:,} but {n_rows:,} rows loaded: about {share:.0%} of rows are missing."
            )
            # Cut off at the end, or thinned out? Compare how much of each tenth of the ids survived.
            kept = pd.cut(ids, 10).value_counts(sort=False) / (max_id / 10)
            if kept.min() > 0.5:
                notes.append(
                    f"The gaps are spread through the whole file ({kept.min():.0%} to {kept.max():.0%} of each tenth "
                    "is there): a thinned sample, not a cut-off end. Shares hold; totals are too low."
                )
    return notes


def _require(df: pd.DataFrame, columns: dict[str, str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")


def load_sessions(path_or_df: str | Path | pd.DataFrame) -> Loaded:
    """Task 1 extract: one row per viewing session."""
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else read_table(path_or_df)
    raw, row_ids = _drop_index_columns(raw.copy())
    _require(raw, SESSION_COLUMNS, "sessions")
    df = raw[list(SESSION_COLUMNS)].rename(columns=SESSION_COLUMNS)

    notes = _truncation_notes(len(df), row_ids)
    df["date"] = excel_serial_to_datetime(df["date"])
    df["program_name"] = clean_title(df["program_name"])
    df["show_name"] = clean_title(df["show_name"])
    df["user_id"] = df["user_id"].astype("int64")
    df["duration_seconds"] = pd.to_numeric(df["duration_seconds"], errors="coerce")
    df["hd"] = df["hd"].astype("int8")
    df["is_series"] = df["program_class"].eq("SERIES/EPISODES")
    for col in ("program_class", "genre"):
        df[col] = df[col].astype("category")

    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        notes.append(f"{bad_dates:,} sessions have an unreadable date.")
    missing_desc = int(df["program_desc"].isna().sum())
    if missing_desc:
        notes.append(f"{missing_desc:,} sessions have no program description.")
    return Loaded(df, notes)


def load_daily(path_or_df: str | Path | pd.DataFrame) -> Loaded:
    """Task 2 extract: total watch hours per day. Missing calendar days are reported."""
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else read_table(path_or_df)
    raw, _ = _drop_index_columns(raw.copy())
    hours_col = next((c for c in raw.columns if "watch_time" in str(c).lower()), None)
    if "date_" not in raw.columns or hours_col is None:
        raise ValueError("daily: expected columns 'date_' and 'Total_watch_time_in_hours'")
    df = pd.DataFrame(
        {"date": excel_serial_to_datetime(raw["date_"]).dt.normalize(), "hours": pd.to_numeric(raw[hours_col])}
    )
    df = df.sort_values("date").reset_index(drop=True)

    notes = []
    dupes = int(df["date"].duplicated().sum())
    if dupes:
        notes.append(f"{dupes} duplicate dates; their hours were summed.")
        df = df.groupby("date", as_index=False)["hours"].sum()
    calendar = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    missing = calendar.difference(df["date"])
    if len(missing):
        notes.append(
            f"{len(missing)} of {len(calendar)} calendar days are missing; monthly totals are not comparable."
        )
        weekend = calendar[calendar.day_of_week >= 5]
        if missing.equals(weekend):
            notes.append("The missing days are exactly the Saturdays and Sundays: this is a weekday-only file.")
    return Loaded(df, notes)


def load_ratings(path_or_df: str | Path | pd.DataFrame) -> Loaded:
    """Task 3 extract: one rating (1–4) per user, title and day."""
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else read_table(path_or_df)
    raw, row_ids = _drop_index_columns(raw.copy())
    _require(raw, RATING_COLUMNS, "ratings")
    df = raw[list(RATING_COLUMNS)].rename(columns=RATING_COLUMNS)
    notes = _truncation_notes(len(df), row_ids)
    df["date"] = excel_serial_to_datetime(df["date"])
    df["program_name"] = clean_title(df["program_name"])
    df["rating"] = df["rating"].astype("int8")
    df["genre"] = df["genre"].astype("category")
    out_of_range = int((~df["rating"].between(1, 4)).sum())
    if out_of_range:
        notes.append(f"{out_of_range:,} ratings fall outside 1–4.")
    return Loaded(df, notes)
