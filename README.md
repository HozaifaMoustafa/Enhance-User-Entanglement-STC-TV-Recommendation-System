# STC TV: what viewers actually watch, and what to recommend next

A data-analytics case study from a virtual work experience with **STC** (Saudi Telecom Company), run through Misk Skills, on its STC TV streaming service. The brief: understand viewing behaviour, forecast watch time, and recommend titles that keep viewers engaged.

The 2024 notebooks are kept in [`archive/2024-notebooks/`](archive/2024-notebooks/). Their code is unchanged; outputs that printed rows of the confidential data have been removed. In 2026 I rebuilt the project. I audited the original work and fixed what was wrong, then replaced the notebooks with a tested Python package: proper forecasting baselines and a recommender that is actually evaluated.

**[Open the interactive dashboard](https://hozaifamoustafa.vercel.app/work/stc-tv/dashboard)**: filter 14 months of viewing by type, month and genre.

**The STC extracts are company data and are not in this repository.** In December 2026 I found the original files again and ran the rebuilt code on them. Every number below comes from that run, saved as aggregates in [`results/real_extract.json`](results/real_extract.json), or from the 2024 notebook outputs in [`results/recorded_2024.json`](results/recorded_2024.json). The recorded 2024 numbers match the original files, so the notebooks were copied correctly. Several of my own 2026 conclusions did not survive, and they are corrected here.

---

## Findings

### 1. The files are samples, and one was missing its weekends

![Data completeness](figures/data_completeness.png)

- The session file has **1,048,575 rows**, exactly Excel's limit, while its row ids go up to 1,247,852. The gaps are spread through the whole file (82% to 85% of every tenth is there). So it was thinned to fit, not cut off at the end: **shares hold, totals are about 16% too low**.
- The daily file has 86 of 120 days because **every Saturday and Sunday is missing**. Its numbers are exactly the session file's daily sums, so the weekends could be restored, and 4 months became 14.

### 2. Cleaning matters: 0.5% of sessions held a quarter of the hours

- **5,415 sessions lasted over 6 hours**, up to 17 days. They hold 25% of all recorded hours. Those are devices left on.
- **102,447 rows repeat** the same viewer, day, title and length to the second. One title repeats up to 700 times for one viewer in a day. Nearly all are movies with plays of about 90 seconds, which looks like a trailer on a loop.
- 27% of sessions are under a minute: browsing, not watching.

What is left is 662,660 real sessions. The tables below use them.

### 3. Movies bring people in; series keep them

![Audience by programme class](figures/audience.png)

| | Movies | Series |
|---|---|---|
| Viewers | 9,529 | 3,259 |
| Hours watched | 75,044 | 186,813 |
| Hours per viewer | **7.9** | **57.3** |

Series are 71% of all viewing hours, from about a third as many people. That share is the same before and after cleaning. The most-watched titles are all series:

![Top titles](figures/top_titles.png)

### 4. HD follows the catalogue, not taste

![HD share by class](figures/hd_mix.png)

65% of movie sessions are in HD, but only 12% of series sessions. Every single episode appears in one quality only, and episodes in SD carry 91% of series hours. Viewers of series had no HD to choose.

### 5. Viewing was falling, and the 2024 conclusion was right

![Hours per day by month](figures/monthly_hours.png)

In 2024 I concluded that viewing hours were declining. In the 2026 audit I wrote that the data couldn't support it, because days were missing. With the weekends restored, it can: from January to April 2018, hours per day fell every month, from **697 to 536 (−23%)**, and the weekly trend is clear (p < 0.001). The year before shows large swings too, so this is a decline over four months, not a law.

### 6. The "ratings" are not ratings

The third file has a rating from 1 to 4 for each session. Set beside the session file, row by row, it turns out to be the session length cut into four equal groups:

| Rating | Session length |
|---|---|
| 1 | 2 to 52 seconds |
| 2 | 53 to 119 seconds |
| 3 | 2 to 22 minutes |
| 4 | over 22 minutes |

No viewer rated anything. So the 2024 "top rated" list was a list of titles that play for long. It also decided what was a series by searching titles for "Ep", which counted **471,589 episode views as movies**. That's how its top 5 movies were all PAW Patrol episodes.

![Series classification](figures/classification.png)

### 7. Trending beats clever; both together beat trending

![Recommenders compared](figures/recommenders.png)

Five recommenders were tested on three separate 4-week periods. Each suggests 10 titles, and only titles **new to that viewer** count.

| | Viewers with a hit in 10 | Share of the catalogue it suggests |
|---|---|---|
| Same genre (the 2024 idea) | 3% | 8% |
| Popular all year | 5% | 2% |
| Item-kNN (viewers with similar taste) | 28% | 36% |
| Popular in the last 4 weeks | 45% | 2% |
| **Recent popularity + item-kNN** | **49%** | **30%** |

Against all-year popularity, item-kNN looks like a big win. Against what is trending now, it loses. Added together with equal weights, they do best on average, and suggest a much wider part of the catalogue. In the last of the three periods, trending alone was still ahead (62% against 58%).

For someone who watched *Moana*, item-kNN suggests *Trolls*, *The Boss Baby*, *Surf's Up: WaveMania*, *The Mermaid Princess* and *The BFG*.

### 8. Forecasting: about 10% off a week ahead

Models were tested on 12 separate weeks, then on 6 separate 4-week periods:

| | Average error, 7 days ahead | Average error, 28 days ahead |
|---|---|---|
| Same as last week (baseline) | 12.6% | 15.4% |
| Same as yesterday | 10.8% | 12.2% |
| Holt-Winters | **10.1%** | 12.5% |
| SARIMA | 10.3% | **11.9%** |

The models beat "same as last week" by 19% to 26% in hours, but "same as yesterday" is close behind. The 2024 forecast can't be compared: it was fitted on its own test set.

---

## What the rebuild does

```
src/stc_tv/
  load.py       read the extracts whatever their extension says, schema checks, sample and gap detection
  clean.py      one set of rules: repeats, browsing, sessions left on, explicit title fixes, show-level titles
  analysis.py   viewers, sessions, hours, per-viewer rates and shares for any breakdown
  forecast.py   daily hours rebuilt from sessions, rolling-origin backtests against simple baselines
  recommend.py  genre, popularity, recent popularity, item-kNN and a blend, scored on several time splits
  dashboard.py  the numbers behind the interactive dashboard, same privacy rules
  report.py     the public aggregates: no viewer-level rows, no title with under 100 viewers
  audit.py      what the 2024 notebooks reported, and where they went wrong
```

**Forecasting.** Missing days are filled for fitting and never scored. A separate regression on weekly means tests whether a trend is real or noise.

**Recommendations.** Interest in a title is log(1 + minutes watched), with episodes counted under their show. Item-kNN uses cosine similarity, damped for titles with few shared viewers. The blend's equal weights were fixed in advance, not tuned on the test weeks.

**Reliability.** 25 tests run in CI on Python 3.10 and 3.13 against a synthetic dataset shaped like the real extracts (`tests/synthetic.py`, never used for any reported number).

## Run it

```bash
pip install -e ".[dev]"
pytest -q                          # 25 tests
python -m stc_tv audit             # findings from the recorded 2024 outputs
python scripts/make_figures.py     # rebuild the charts above
```

With the original extracts in `data/raw/` (see [`data/README.md`](data/README.md)):

```bash
python -m stc_tv run --sessions data/raw/T1.xlsb --daily data/raw/T2.xlsb --ratings data/raw/T3.xlsb
```

This writes every table, `real_extract.json` and `dashboard.json` to `results/latest/`, and prints every data-quality issue it finds.

## Credits

The 2024 project was a team effort during the STC virtual work experience. The descriptive analysis and the forecasting notebook were mine, and I contributed to the recommendation system. The 2026 audit, rebuild and rerun are mine.

Tools: Python, pandas, NumPy, SciPy, scikit-learn, statsmodels, Matplotlib, pytest, GitHub Actions.
