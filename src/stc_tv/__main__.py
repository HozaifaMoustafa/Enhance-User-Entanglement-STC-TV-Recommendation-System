"""Command line: `python -m stc_tv audit` or `python -m stc_tv run --sessions ... --daily ... --ratings ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import analysis, audit, clean, dashboard, forecast, recommend, report
from .load import load_daily, load_ratings, load_sessions


def _write(df, out: Path, name: str) -> None:
    df.to_csv(out / f"{name}.csv", index=False)


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    notes: dict[str, list[str]] = {}
    kept = {}

    if args.sessions:
        loaded = load_sessions(args.sessions)
        notes["sessions"] = loaded.notes
        kept["sessions"] = loaded
        sessions = loaded.data
        (out / "cleaning.json").write_text(json.dumps(clean.cleaning_report(sessions), indent=2))
        watched = clean.split_sessions(sessions)["watched"]
        _write(analysis.summarize(watched, "program_class"), out, "by_class")
        _write(analysis.hd_mix(watched), out, "hd_mix")
        _write(analysis.top_titles(watched, 20), out, "top_titles")
        _write(analysis.genre_table(watched), out, "genres")
        _write(analysis.monthly_activity(watched), out, "monthly")
        if not (args.daily and args.ratings):  # the full report below evaluates it anyway
            _write(recommend.evaluate_windows(watched, k=args.k, test_weeks=args.test_weeks), out, "recommender_eval")

    if args.daily:
        loaded = load_daily(args.daily)
        notes["daily"] = loaded.notes
        kept["daily"] = loaded
        daily = loaded.data
        results = forecast.backtest(daily, horizon=args.horizon)
        _write(results, out, "forecast_folds")
        _write(forecast.leaderboard(results), out, "forecast_leaderboard")
        (out / "trend.json").write_text(json.dumps({"trend": forecast.trend_test(daily),
                                                    "adf": forecast.adf(daily)}, indent=2))

    if args.ratings:
        loaded = load_ratings(args.ratings)
        notes["ratings"] = loaded.notes
        kept["ratings"] = loaded
        recommend.weighted_rating(loaded.data).head(50).reset_index().to_csv(out / "weighted_rating.csv", index=False)

    if len(kept) == 3:
        (out / "real_extract.json").write_text(json.dumps(report.build(**kept), indent=2, default=str))

    if "sessions" in kept:
        public = dashboard.build(kept["sessions"].data)
        (out / "dashboard.json").write_text(json.dumps(public, ensure_ascii=False, separators=(",", ":")))

    (out / "data_notes.json").write_text(json.dumps(notes, indent=2))
    for name, items in notes.items():
        for note in items:
            print(f"[{name}] {note}")
    print(f"Results written to {out}/")


def main() -> None:
    p = argparse.ArgumentParser(prog="stc_tv")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit", help="Findings from the recorded 2024 outputs (no raw data needed)")
    r = sub.add_parser("run", help="Full analysis on the raw extracts")
    r.add_argument("--sessions", help="Task 1 extract (.xlsb/.csv/.parquet)")
    r.add_argument("--daily", help="Task 2 extract")
    r.add_argument("--ratings", help="Task 3 extract")
    r.add_argument("--out", default="results/latest")
    r.add_argument("--horizon", type=int, default=7)
    r.add_argument("--k", type=int, default=10)
    r.add_argument("--test-weeks", type=int, default=4)
    args = p.parse_args()
    if args.cmd == "audit":
        print(json.dumps(audit.findings(audit.load_recorded()), indent=2, default=str))
    else:
        run(args)


if __name__ == "__main__":
    main()
