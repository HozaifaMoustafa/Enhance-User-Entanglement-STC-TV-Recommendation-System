"""Draw the README figures from results/real_extract.json (aggregates of a real run), and the
2024 classification mistake from results/recorded_2024.json.

Run: PYTHONPATH=src python scripts/make_figures.py
One accent colour marks the point of each chart; everything else is muted context,
and every bar carries a direct label, so no chart relies on colour alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from stc_tv.audit import findings, load_recorded

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
REAL = ROOT / "results" / "real_extract.json"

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


def completeness(r: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    rows = [("Viewing sessions", 1_048_575, 1_247_852, "1,048,575 of 1,247,852 rows"),
            ("Daily watch time", 86, 120, "86 of 120 days")]
    for ax, (title, have, total, label) in zip(axes, rows):
        ax.barh([0], [total], color=CONTEXT, height=0.5)
        ax.barh([0], [have], color=ACCENT, height=0.5)
        ax.set_yticks([])
        ax.set_xlim(0, total * 1.02)
        ax.set_title(title, fontsize=13)
        ax.text(have / 2, 0, label, ha="center", va="center", color=INK, fontsize=12, fontweight="bold")
        ax.text(have + (total - have) / 2, 0, f"{1 - have / total:.0%}\nleft out", ha="center", va="center",
                color=INK, fontsize=10.5)
        _frame(ax, "rows" if total > 1000 else "days")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    fig.suptitle("What was left out, and how", x=0.012, ha="left", fontsize=17, fontweight="bold")
    _note(fig, "Sessions: gaps are spread evenly (82-85% of every tenth survives), so shares hold. "
               "Daily file: every Saturday and Sunday is missing.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT / "data_completeness.png", dpi=170)
    plt.close(fig)


def _by_class(r: dict) -> tuple[dict, dict]:
    rows = {x["program_class"]: x for x in r["by_class"]}
    return rows["MOVIE"], rows["SERIES/EPISODES"]


def audience(r: dict):
    mov, ser = _by_class(r)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    panels = [(axes[0], "Viewers", "users", lambda v: f"{v:,.0f}", "unique viewers", 0),
              (axes[1], "Hours watched per viewer", "hours_per_user", lambda v: f"{v:.1f} h", "hours per viewer", 1)]
    for ax, title, key, fmt, xlabel, hi in panels:
        vals = [mov[key], ser[key]]
        colors = [CONTEXT, CONTEXT]
        colors[hi] = ACCENT
        ax.barh(["Movies", "Series"], vals, color=colors, height=0.55)
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            ax.text(v, i, f"  {fmt(v)}", va="center", color=INK, fontsize=12, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_title(title, fontsize=13)
        _frame(ax, xlabel)
    fig.suptitle("Movies bring people in; series keep them", x=0.012, ha="left", fontsize=17, fontweight="bold")
    _note(fig, f"Cleaned sessions, March 2017 to April 2018. Series are {ser['hours_share']:.0%} of all hours.")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(OUT / "audience.png", dpi=170)
    plt.close(fig)


def _bars(name: str, labels: list[str], vals: list[float], fmt, title: str, xlabel: str, note: str,
          accent: set[int], height: float = 3.6):
    fig, ax = plt.subplots(figsize=(12, height))
    ax.barh(labels, vals, color=[ACCENT if i in accent else CONTEXT for i in range(len(vals))], height=0.6)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {fmt(v)}", va="center", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.16)
    ax.set_title(title)
    _frame(ax, xlabel)
    _note(fig, note)
    fig.tight_layout(rect=(0, 0.28 / height, 1, 1))
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)


def hd_mix(r: dict):
    hd = {x["program_class"]: x["sessions_share_in_class"] * 100 for x in r["hd_mix"] if x["hd"] == 1}
    _bars("hd_mix", ["Movies", "Series"], [hd["MOVIE"], hd["SERIES/EPISODES"]], lambda v: f"{v:.0f}%",
          "Share of sessions watched in HD", "% of sessions",
          "Each episode appears in one quality only, so for series this is the catalogue, not a choice.", {0}, 3.0)


def top_titles(r: dict):
    top = r["top_titles"][:10]
    _bars("top_titles", [t["title"] for t in top], [t["hours"] for t in top], lambda v: f"{v:,.0f}",
          "Most-watched titles, with episodes counted under their show", "hours watched",
          "Cleaned sessions. All ten are series.", {0}, 5.4)


def monthly(r: dict):
    rows = r["monthly"]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = range(len(rows))
    vals = [m["hours_per_day"] for m in rows]
    ax.bar(x, vals, color=[ACCENT if m["month"] >= "2018-01" else CONTEXT for m in rows], width=0.68)
    for i, v in enumerate(vals):
        ax.text(i, v + 12, f"{v:,.0f}", ha="center", color=INK, fontsize=11, fontweight="bold")
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(list(x), [names[int(m["month"][5:]) - 1] + ("\n" + m["month"][:4] if i == 0 or m["month"].endswith("-01") else "")
                            for i, m in enumerate(rows)])
    ax.tick_params(axis="x", colors=INK, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ax.set_title("Hours watched per day, by month")
    _note(fig, "Cleaned sessions, weekends included. The extract is a sample: about 16% of all rows are not in it.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "monthly_hours.png", dpi=170)
    plt.close(fig)


def recommenders(r: dict):
    names = {"genre": "Same genre\n(the 2024 idea)", "popularity": "Popular all year", "item_knn": "Item-kNN",
             "popularity_recent": "Popular in the\nlast 4 weeks", "blend": "Recent + item-kNN"}
    score = {x["model"]: x["hit_rate@10"] * 100 for x in r["recommender_mean"]}
    _bars("recommenders", list(names.values()), [score[k] for k in names], lambda v: f"{v:.0f}%",
          "Viewers who later watched at least one of 10 suggestions", "% of viewers, average of three 4-week tests",
          "Only titles new to the viewer count. About 1,500 viewers per test.", {4}, 4.6)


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
               "The ratings file holds the same 1,048,575 rows as the sessions file, checked row by row.")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "classification.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    real = json.loads(REAL.read_text())
    for draw in (completeness, audience, hd_mix, top_titles, monthly, recommenders):
        draw(real)
    classification(findings(load_recorded()))
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
