"""Draw the README figures from results/recorded_2024.json (the saved 2024 outputs).

Run: PYTHONPATH=src python scripts/make_figures.py
One accent colour marks the point of each chart; everything else is muted context,
and every bar carries a direct label, so no chart relies on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from stc_tv.audit import findings, load_recorded

OUT = Path(__file__).resolve().parents[1] / "figures"

BG = "#13162e"
INK = "#f4efe2"
MUTED = "#a3a5c6"
CONTEXT = "#353a68"
ACCENT = "#4f86e0"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": CONTEXT, "font.size": 12, "axes.titlesize": 16, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "font.family": "DejaVu Sans",
})


def _frame(ax, xlabel: str | None = None):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=CONTEXT, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def _note(fig, text: str):
    fig.text(0.012, 0.02, text, color=MUTED, fontsize=9.5, ha="left", va="bottom")


def completeness(f: dict):
    c = f["completeness"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    items = [
        (axes[0], "Viewing sessions", c["sessions_rows_loaded"], c["sessions_max_source_id"],
         f"{c['sessions_rows_loaded']:,} of {c['sessions_max_source_id']:,} rows", "rows"),
        (axes[1], "Daily watch time", c["daily_days_observed"], c["daily_days_in_range"],
         f"{c['daily_days_observed']} of {c['daily_days_in_range']} days", "days"),
    ]
    for ax, title, have, total, label, unit in items:
        ax.barh([0], [total], color=CONTEXT, height=0.5)
        ax.barh([0], [have], color=ACCENT, height=0.5)
        ax.set_yticks([])
        ax.set_xlim(0, total * 1.02)
        ax.set_title(title, fontsize=13)
        ax.text(have / 2, 0, label, ha="center", va="center", color=INK, fontsize=12, fontweight="bold")
        ax.text(have + (total - have) / 2, 0, f"{1 - have / total:.0%}\nmissing", ha="center", va="center",
                color=INK, fontsize=10.5)
        _frame(ax, unit)
    fig.suptitle("The data arrived incomplete", x=0.012, ha="left", fontsize=17, fontweight="bold")
    _note(fig, "Sessions stop at 1,048,575 rows, Excel's limit; row ids go to 1,247,852. "
               "The daily file covers 1 Jan–30 Apr 2018 but has 86 rows.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT / "data_completeness.png", dpi=170)
    plt.close(fig)


def audience(f: dict):
    a = f["audience"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    panels = [
        (axes[0], "Viewers", [a["movie_users"], a["series_users"]], lambda v: f"{v:,.0f}", "unique users", 0),
        (axes[1], "Hours watched per viewer", [a["movie_hours_per_user"], a["series_hours_per_user"]],
         lambda v: f"{v:.1f} h", "hours per user", 1),
    ]
    for ax, title, vals, fmt, xlabel, hi in panels:
        colors = [CONTEXT, CONTEXT]
        colors[hi] = ACCENT
        ax.barh(["Movies", "Series"], vals, color=colors, height=0.55)
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            ax.text(v, i, f"  {fmt(v)}", va="center", color=INK, fontsize=12, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_title(title, fontsize=13)
        _frame(ax, xlabel)
    fig.suptitle("Movies reach 3× more people; series viewers watch 7× more each",
                 x=0.012, ha="left", fontsize=17, fontweight="bold")
    _note(fig, f"Series are {a['series_hours_share']:.0%} of all hours. "
               "Source: STC_T1 outputs (cell 26), before any cleaning.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT / "audience.png", dpi=170)
    plt.close(fig)


def hd_mix(f: dict):
    h = f["hd"]
    labels = ["Movies", "All sessions", "Series"]
    vals = [h["hd_share_of_sessions_movies"], h["hd_share_of_sessions_all"], h["hd_share_of_sessions_series"]]
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.barh(labels, [1, 1, 1], color=CONTEXT, height=0.55)
    ax.barh(labels, vals, color=[ACCENT, ACCENT, ACCENT], height=0.55)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:.0%} HD", va="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_title("Movies are mostly watched in HD, series mostly in SD")
    _frame(ax, "share of sessions in HD")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    _note(fig, "68% of movie sessions are HD but only 13% of series sessions, which points to what is offered "
               "in HD rather than taste. Source: STC_T1 cells 32–37.")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "hd_mix.png", dpi=170)
    plt.close(fig)


def top_titles(f: dict):
    ranking = f["top10"]["merged_ranking_hours"]
    titles, hours = list(ranking)[::-1], list(ranking.values())[::-1]
    colors = [ACCENT if t == "The Amazing Spider-Man" else CONTEXT for t in titles]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.barh(titles, hours, color=colors, height=0.62)
    for i, v in enumerate(hours):
        ax.text(v, i, f"  {v:,.0f} h", va="center", color=INK, fontsize=11)
    ax.set_xlim(0, max(hours) * 1.15)
    ax.set_title("Top titles by hours, after merging duplicates", loc="left", x=-0.33)
    _frame(ax, "hours watched")
    _note(fig, "The 2024 top 10 listed The Amazing Spider-Man twice (one copy had a trailing space), "
               "at #7 and #10. Merged, it is #3 of the recorded top 10. Lost initial S's restored by hand.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "top_titles.png", dpi=170)
    plt.close(fig)


def classification(f: dict):
    c = f["classification"]
    labels = ["Series rows by the\nprogram_class column", "Series rows found by\nsearching titles for \"Ep\""]
    vals = [c["series_rows_by_class_column"], c["series_rows_by_Ep_substring"]]
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.barh(labels, vals, color=[ACCENT, CONTEXT], height=0.55)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:,}", va="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("The 2024 recommender treated 471,589 episode views as movies")
    _frame(ax, "rows")
    _note(fig, "So its recorded \"top 5 movies\" were all PAW Patrol episodes. "
               "Comparison assumes the T1 and T3 extracts hold the same rows (same count, dates and first rows).")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "classification.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    f = findings(load_recorded())
    completeness(f)
    audience(f)
    hd_mix(f)
    top_titles(f)
    classification(f)
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
