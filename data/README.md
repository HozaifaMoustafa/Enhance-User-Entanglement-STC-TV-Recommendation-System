# Data

The three STC TV extracts are **not in this repository** and are not available any more. They were company data from the internship, so even if found they stay out of git.

To re-run the full analysis, put them in `data/raw/` (ignored by git) and run:

```bash
python -m stc_tv run --sessions data/raw/T1.xlsb --daily data/raw/T2.xlsb --ratings data/raw/T3.xlsb
```

| File | One row per | Columns |
|---|---|---|
| T1 | viewing session | `date_` (Excel serial), `user_id_maped`, `program_name`, `duration_seconds`, `program_class` (MOVIE, SERIES/EPISODES), `season`, `episode`, `program_desc`, `program_genre`, `series_title`, `hd`, `original_name` |
| T2 | day | `date_`, `Total_watch_time_in_houres` |
| T3 | rating | `user_id_maped`, `program_name`, `rating` (1–4), `date_`, `program_genre` |

The loaders also take `.csv` and `.parquet` copies with the same columns.
