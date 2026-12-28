# STC TV case study

Read `README.md` first. This repo is a portfolio case study rebuilt in 2026 from Hozaifa's 2024 notebooks from a virtual work experience with STC and Misk Skills (kept in `archive/2024-notebooks/`, code unchanged, outputs with raw rows removed). Don't call it an internship.

## Rules
- The raw STC extracts are company data: never commit them or any viewer-level row, never invent numbers. Hozaifa keeps them in a separate private place; ask for access. Reported figures come only from `results/real_extract.json` (aggregates of a real run, built by `report.py`) or `results/recorded_2024.json` (the saved 2024 notebook outputs).
- After a new run, copy `results/latest/real_extract.json` and `dashboard.json` to `results/`, then update README and the portfolio (`src/content/stc-dashboard.json` there is a copy of `dashboard.json`).
- `tests/synthetic.py` is synthetic and must never feed a reported number.
- Before pushing: `pip install -e ".[dev]" && pytest -q && python scripts/make_figures.py`.
- Charts use the Desert Night palette: background `#13162e`, one accent `#4f86e0`, muted context `#353a68`, direct labels on every bar.
- After every change, commit and push: work may continue in another session with no memory of this one. The portfolio site (`HozaifaMoustafa/portfolio`) shows this project; update its `HANDOFF.md` when the story changes.
