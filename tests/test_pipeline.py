import numpy as np
import pandas as pd
import pytest

from stc_tv import analysis, audit, clean, dashboard, forecast, recommend, report
from stc_tv.load import EXCEL_MAX_DATA_ROWS, _truncation_notes, excel_serial_to_datetime, load_daily, load_ratings, load_sessions, read_table

import synthetic


@pytest.fixture(scope="module")
def sessions():
    return load_sessions(synthetic.sessions()).data


def test_excel_serial_dates():
    s = excel_serial_to_datetime(pd.Series([42808, 43220, 43101.5]))
    assert s.iloc[0] == pd.Timestamp("2017-03-14")
    assert s.iloc[1] == pd.Timestamp("2018-04-30")
    assert s.iloc[2] == pd.Timestamp("2018-01-01 12:00")


def test_truncation_is_reported():
    notes = _truncation_notes(EXCEL_MAX_DATA_ROWS, pd.Series([1, 1_247_852]))
    assert any("row limit" in n for n in notes)
    assert any("16%" in n for n in notes)


def test_thinned_sample_is_told_apart_from_a_cut_off_file():
    ids = pd.Series(np.arange(1, 100_001))
    thinned = ids[ids % 6 != 0]
    cut = pd.concat([ids[:50_000], pd.Series([100_000])])
    assert any("thinned sample" in n for n in _truncation_notes(len(thinned), pd.concat([thinned, pd.Series([100_001])])))
    assert not any("thinned sample" in n for n in _truncation_notes(len(cut), cut))


def test_xlsx_named_xlsb_still_loads(tmp_path):
    path = tmp_path / "T2.xlsb"
    with path.open("wb") as fh:
        synthetic.daily().to_excel(fh, index=False, engine="openpyxl")
    assert len(load_daily(read_table(path)).data) == 100


def test_weekday_only_file_is_named():
    full = synthetic.daily(missing=0)
    weekdays = full[full["date_"].dt.day_of_week < 5]
    assert any("weekday-only" in n for n in load_daily(weekdays).notes)


def test_repeated_events_count_once(sessions):
    doubled = pd.concat([sessions, sessions.head(50)], ignore_index=True)
    a, b = clean.split_sessions(sessions), clean.split_sessions(doubled)
    assert len(b["repeats"]) == len(a["repeats"]) + 50
    assert len(b["watched"]) == len(a["watched"])


def test_daily_from_sessions_adds_up(sessions):
    daily = forecast.daily_from_sessions(sessions)
    assert daily["hours"].sum() == pytest.approx(sessions["duration_seconds"].sum() / 3600)


def test_rating_made_from_length_is_spotted(sessions):
    fake = pd.DataFrame({"user_id": sessions["user_id"], "date": sessions["date"],
                         "rating": pd.qcut(sessions["duration_seconds"], 4, labels=False) + 1})
    r = recommend.rating_duration_ranges(sessions, fake)
    assert (r["min"].to_numpy()[1:] > r["max"].to_numpy()[:-1]).all()
    assert recommend.rating_duration_ranges(sessions.head(10), fake) is None


def test_public_report_hides_small_groups():
    s, r = load_sessions(synthetic.sessions(n_days=200)), load_ratings(synthetic.ratings())
    d = load_daily(synthetic.daily())
    out = report.build(s, d, r)
    assert all(t["users"] >= report.MIN_VIEWERS for t in out["top_titles"])
    assert "user_id" not in str(out)


def test_dashboard_adds_up_and_hides_small_groups(monkeypatch):
    raw = load_sessions(synthetic.sessions(n_days=200)).data
    monkeypatch.setattr(dashboard, "MIN_VIEWERS", 20)
    out = dashboard.build(raw)
    watched = clean.split_sessions(raw)["watched"]
    assert sum(v or 0 for c in out["daily"].values() for v in c) == pytest.approx(watched["duration_seconds"].sum() / 3600, rel=1e-3)
    assert out["viewers"]["all"][0][-1] == watched["user_id"].nunique()
    assert sum(sum(m) for c in out["lengths"].values() for m in c) == len(watched)
    assert all(t["v"] >= 20 for t in out["titles"])
    assert "user_id" not in str(out)
    monkeypatch.setattr(dashboard, "MIN_CELL", 10**6)
    assert all(v is None for t in dashboard.build(raw)["titles"] for v in t["m"])


def test_titles_are_trimmed(sessions):
    assert not sessions["program_name"].str.endswith(" ").any()


def test_series_come_from_class_column(sessions):
    assert sessions.loc[sessions["is_series"], "program_class"].eq("SERIES/EPISODES").all()


def test_known_title_fixes():
    fixed = clean.fix_titles(pd.Series(["The murfs", "Moana"]))
    assert fixed.tolist() == ["The Smurfs", "Moana"]


def test_cleaning_split_is_complete(sessions):
    parts = clean.split_sessions(sessions)
    assert sum(len(p) for p in parts.values()) == len(sessions)
    assert parts["watched"]["duration_seconds"].between(clean.MIN_WATCH_SECONDS, clean.MAX_SESSION_SECONDS).all()


def test_summaries_add_up(sessions):
    table = analysis.summarize(sessions, "program_class")
    assert table["sessions"].sum() == len(sessions)
    assert table["hours"].sum() == pytest.approx(sessions["duration_seconds"].sum() / 3600)
    assert table["hours_share"].sum() == pytest.approx(1)


def test_top_titles_roll_up_series(sessions):
    top = analysis.top_titles(sessions, 50)
    assert top["title"].is_unique


def test_hd_mix_shares(sessions):
    mix = analysis.hd_mix(sessions)
    sums = mix.groupby("program_class", observed=True)["sessions_share_in_class"].sum()
    assert np.allclose(sums, 1)


def test_daily_gaps_reported():
    loaded = load_daily(synthetic.daily(missing=20))
    assert any("20 of 120" in n for n in loaded.notes)
    cal = forecast.to_calendar(loaded.data)
    assert len(cal) == 120 and cal["observed"].sum() == 100
    assert cal["hours_filled"].notna().all()


def test_backtest_scores_only_observed_days():
    daily = load_daily(synthetic.daily()).data
    res = forecast.backtest(daily, horizon=7, folds=3)
    assert set(res["model"]) == set(forecast.MODELS)
    assert (res["days_scored"] <= 7).all()
    board = forecast.leaderboard(res)
    # weekly pattern in the synthetic data: seasonal models must beat the flat naive forecast
    mae = board.set_index("model")["mae"]
    assert mae["seasonal_naive"] < mae["naive"]


def test_trend_and_adf_run():
    daily = load_daily(synthetic.daily()).data
    assert {"slope_hours_per_week", "p_value"} <= set(forecast.trend_test(daily))
    assert forecast.adf(daily)["nobs"] > 0


def test_item_knn_beats_popularity(sessions):
    watched = clean.split_sessions(sessions)["watched"]
    res = recommend.evaluate(watched, k=5, test_weeks=4).set_index("model")
    assert res.loc["item_knn", "recall@5"] > res.loc["popularity", "recall@5"]


def test_recommendations_exclude_seen(sessions):
    inter = recommend.build_interactions(sessions)
    model = recommend.ItemKNN().fit(inter)
    user = inter.users[0]
    seen = set(inter.titles[inter.matrix[0].indices])
    recs = recommend.recommend(model, inter, user, n=5)
    assert recs and not (set(recs) & seen)


def test_similar_titles_stay_in_taste_group(sessions):
    model = recommend.ItemKNN().fit(recommend.build_interactions(sessions))
    sims = [t for t, _ in recommend.similar_titles(model, "Kids Movie 0", n=5)]
    assert sum(t.startswith("Kids") for t in sims) >= 4


def test_weighted_rating():
    loaded = load_ratings(synthetic.ratings())
    table = recommend.weighted_rating(loaded.data)
    assert table["score"].between(1, 4).all()


def test_audit_on_recorded_outputs():
    f = audit.findings(audit.load_recorded())
    assert f["completeness"]["sessions_missing_share"] == pytest.approx(0.1597, abs=1e-4)
    assert f["completeness"]["daily_missing_days"] == 34
    assert f["classification"]["episode_rows_counted_as_movies"] == 471_589
    assert list(f["top10"]["merged_ranking_hours"])[2] == "The Amazing Spider-Man"
