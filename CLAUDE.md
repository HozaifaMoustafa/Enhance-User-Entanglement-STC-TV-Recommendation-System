# STC TV case study

Read `README.md` first. This repo is a portfolio case study rebuilt in 2026 from Hozaifa's 2024 STC internship notebooks (kept unchanged in `archive/2024-internship/`).

## Rules
- The raw STC data is gone and is company data: never commit it, never invent numbers. Reported figures come only from `results/recorded_2024.json` (copied from the saved notebook outputs, with cell references) or from a real run on the extracts.
- `tests/synthetic.py` is synthetic and must never feed a reported number.
- Before pushing: `pip install -e ".[dev]" && pytest -q && python scripts/make_figures.py`.
- Charts use the Desert Night palette: background `#13162e`, one accent `#4f86e0`, muted context `#353a68`, direct labels on every bar.
- After every change, commit and push: work may continue in another session with no memory of this one. The portfolio site (`HozaifaMoustafa/portfolio`) shows this project; update its `HANDOFF.md` when the story changes.
