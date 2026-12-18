# STC TV: what viewers actually watch, and what to recommend next

A data-analytics case study from my internship at **STC** (Saudi Telecom Company), on its STC TV streaming service. The brief: understand viewing behaviour, forecast watch time, and recommend titles that keep viewers engaged.

The 2024 internship notebooks are kept unchanged in [`archive/2024-internship/`](archive/2024-internship/). In 2026 I rebuilt the project. I audited the original work and fixed what was wrong, then replaced the notebooks with a tested Python package: proper forecasting baselines and a recommender that is actually evaluated.

**The raw STC data is no longer available,** and as company data it would not be published anyway. Every number below comes from the saved outputs of the original notebooks, copied cell by cell into [`results/recorded_2024.json`](results/recorded_2024.json). Nothing is estimated. The code runs end to end on synthetic data in the test suite and is ready for the real extracts.

---

## Findings

### 1. The data arrived incomplete, and nobody flagged it

![Data completeness](figures/data_completeness.png)

- The session extract stops at **1,048,575 rows**, exactly Excel's row limit. Its row ids go up to 1,247,852, so about **16% of sessions are missing**. Every total in the 2024 analysis is an undercount.
- The daily watch-time file covers 1 January to 30 April 2018 but has **86 rows for 120 days**. The 2024 conclusion that "viewing hours are declining" compared monthly totals, and those totals depend on how many days each month happens to have in the file. They can't support that claim.

The loaders in this repo now check for both problems and report them on every run.

### 2. Movies bring people in; series keep them

![Audience by programme class](figures/audience.png)

| | Movies | Series |
|---|---|---|
| Viewers | 11,355 | 3,901 |
| Hours watched | 103,444 | 255,098 |
| Hours per viewer | **9.1** | **65.4** |
| Minutes per session | 12.7 | 27.3 |

Series are 71% of all viewing hours, but from fewer than a third as many people. Each kind of content needs its own engagement metric: reach for movies, depth for series.

### 3. HD use follows the catalogue

![HD share by class](figures/hd_mix.png)

Overall, 61% of sessions and 75% of hours are SD, which reads like a preference for SD. Splitting by class tells a different story: 68% of movie sessions are HD, but only 13% of series sessions. That pattern points to what is offered in HD, not to taste. It's worth checking against the catalogue before anyone invests in either format.

### 4. Cleaning changes the ranking

![Top titles](figures/top_titles.png)

Titles were never trimmed, so *The Amazing Spider-Man* appeared twice in the top 10: once at #7 and again, with a trailing space, at #10. Merged, it is **#3**. The extract also dropped the initial capital S from English titles ("The murfs", "100 treets"). These fixes are now explicit and testable (`stc_tv.clean`).

Sessions also need a definition of "watching". The median session lasted **119 seconds**, a quarter lasted under 52 seconds, and the longest ran **17 days**. The rebuild separates browsing (under 60 s) and implausible sessions (over 6 h) from real viewing, and reports how much of each it set aside.

### 5. The 2024 recommender recommended the wrong things

![Series classification](figures/classification.png)

- It decided what was a series by searching titles for "Ep". That found 88,585 series rows, while the `program_class` column says 560,174. So about **471,589 episode views were counted as movies**, and the recorded "top 5 movies" were all PAW Patrol episodes. (This assumes the T1 and T3 extracts hold the same rows. They match on row count, date range and first rows.)
- Its "content-based" model used genre as the only feature. With 16 genres, every title in a genre is equally similar to every other one. That's why *Weeds* returned other comedies in alphabetical order (*Al Bayt Al Kabeer*, *Ana Wa Baba Wa Mama*, *Black-ish*…).
- Nothing measured whether any recommendation was good.

### 6. The 2024 forecast needs redoing

The forecasting notebook was mine, so I audited it hardest:

- The model was fitted on the test set, and the cell raised an error.
- The stationarity test printed data values in place of its statistics.
- The "training" error compared training actuals with test-period forecasts.
- ARIMA(12,1,12), with 25 parameters, was fitted to about 68 training days, and a 12-period seasonal cycle was used on daily data, where the natural cycle is 7 days.

---

## What the rebuild does

```
src/stc_tv/
  load.py       read .xlsb/.csv/.parquet, vectorised Excel dates, schema checks, truncation and gap detection
  clean.py      one set of rules: browsing vs viewing, outliers, explicit title fixes, show-level titles
  analysis.py   users, sessions, hours, per-user rates and shares for any breakdown
  forecast.py   rolling-origin backtests; models must beat "same as last week"
  recommend.py  item-item collaborative filtering vs popularity, scored on a time split
  audit.py      the findings above, computed from the recorded 2024 outputs
```

**Forecasting.** Missing days are made explicit, interpolated for fitting, and never scored. Each model forecasts 7 days ahead from several cut-off points. It's compared with naive, seasonal-naive (last week repeated) and 4-week-mean baselines, and reported as skill over seasonal-naive. Candidates: damped Holt-Winters with weekly seasonality, and SARIMA(1,0,1)(1,0,1)₇. A separate regression on weekly means tests whether a downward trend is real or noise.

**Recommendations.** These are built from behaviour, not genre. Each user's interest in a title is log(1 + minutes watched), with series rolled up to show level. Item-item cosine similarity, damped for titles with few shared viewers, is compared against a most-watched baseline. Both are scored on the last 4 weeks, counting only titles the user had **not** watched before (precision@10, recall@10, hit rate and catalogue coverage). The IMDb-style weighted rating from the original notebook is kept for a "top rated" shelf, at show level.

**Reliability.** 17 tests run in CI on Python 3.10 and 3.13 against a synthetic dataset shaped like the real extracts (`tests/synthetic.py`, clearly marked, never used for any reported number). The tests check that totals add up, missing days are never scored, recommendations exclude what a user has seen, and the recommender beats popularity when taste groups exist.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                          # 17 tests
python -m stc_tv audit             # findings from the recorded 2024 outputs
python scripts/make_figures.py     # rebuild the charts above
```

With the original extracts in `data/raw/` (see [`data/README.md`](data/README.md)):

```bash
python -m stc_tv run --sessions data/raw/T1.xlsb --daily data/raw/T2.xlsb --ratings data/raw/T3.xlsb
```

This writes cleaned breakdowns, the forecast leaderboard, the trend test and the recommender evaluation to `results/latest/`, and prints every data-quality issue it finds.

## Credits

The 2024 project was a team effort during the STC internship. The descriptive analysis and the forecasting notebook were mine, and I contributed to the recommendation system. The 2026 audit and rebuild are mine.

Tools: Python, pandas, NumPy, SciPy, scikit-learn, statsmodels, Matplotlib, pytest, GitHub Actions.
