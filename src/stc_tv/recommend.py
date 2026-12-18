"""Recommendations from viewing behaviour, evaluated on a time split.

The 2024 notebook recommended by genre alone, which returns every title in the same genre
in alphabetical order. Here, two models are compared on the same held-out future weeks:

* popularity: the most-watched titles in the training period (the baseline to beat)
* item-item collaborative filtering: titles watched by the same people, weighted by hours

Implicit feedback: a user "likes" a title in proportion to log(1 + minutes watched).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from .clean import title_key


@dataclass
class Interactions:
    matrix: sparse.csr_matrix  # users x titles
    users: pd.Index
    titles: pd.Index


def build_interactions(sessions: pd.DataFrame, users: pd.Index | None = None,
                       titles: pd.Index | None = None) -> Interactions:
    frame = sessions.assign(title=title_key(sessions))
    agg = frame.groupby(["user_id", "title"], observed=True)["duration_seconds"].sum().reset_index()
    users = users if users is not None else pd.Index(sorted(agg["user_id"].unique()))
    titles = titles if titles is not None else pd.Index(sorted(agg["title"].unique()))
    agg = agg[agg["user_id"].isin(users) & agg["title"].isin(titles)]
    rows = users.get_indexer(agg["user_id"])
    cols = titles.get_indexer(agg["title"])
    weights = np.log1p(agg["duration_seconds"].to_numpy() / 60)
    m = sparse.csr_matrix((weights, (rows, cols)), shape=(len(users), len(titles)))
    return Interactions(m, users, titles)


class Popularity:
    def fit(self, inter: Interactions) -> "Popularity":
        self.scores = np.asarray((inter.matrix > 0).sum(axis=0)).ravel().astype(float)
        self.inter = inter
        return self

    def score(self, user_rows: np.ndarray) -> np.ndarray:
        return np.tile(self.scores, (len(user_rows), 1))


class ItemKNN:
    """Cosine similarity between titles, keeping each title's `k` nearest neighbours."""

    def __init__(self, k: int = 50, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, inter: Interactions) -> "ItemKNN":
        x = normalize(inter.matrix.T.tocsr(), axis=1)  # titles x users
        sim = (x @ x.T).tocsr()
        sim.setdiag(0)
        sim.eliminate_zeros()
        co = ((inter.matrix > 0).T.astype(float) @ (inter.matrix > 0).astype(float)).tocsr()
        co.data = co.data / (co.data + self.shrink)  # damp similarities built on few shared viewers
        sim = sim.multiply(co).tocsr()
        self.sim = _top_k_per_row(sim, self.k)
        self.inter = inter
        return self

    def score(self, user_rows: np.ndarray) -> np.ndarray:
        return np.asarray((self.inter.matrix[user_rows] @ self.sim.T).todense())


def _top_k_per_row(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    m = m.tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        start, end = m.indptr[i], m.indptr[i + 1]
        if end == start:
            continue
        data, idx = m.data[start:end], m.indices[start:end]
        keep = np.argsort(-data)[:k]
        rows.extend([i] * len(keep))
        cols.extend(idx[keep])
        vals.extend(data[keep])
    return sparse.csr_matrix((vals, (rows, cols)), shape=m.shape)


def recommend(model, inter: Interactions, user_id, n: int = 10) -> list[str]:
    row = inter.users.get_loc(user_id)
    scores = model.score(np.array([row]))[0]
    seen = inter.matrix[row].indices
    scores[seen] = -np.inf
    top = np.argsort(-scores)[:n]
    return [inter.titles[i] for i in top if np.isfinite(scores[i])]


def similar_titles(model: ItemKNN, title: str, n: int = 10) -> list[tuple[str, float]]:
    i = model.inter.titles.get_loc(title)
    row = model.sim[i]
    order = np.argsort(-row.data)[:n]
    return [(model.inter.titles[row.indices[j]], float(row.data[j])) for j in order]


def time_split(sessions: pd.DataFrame, test_weeks: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = sessions["date"].max() - pd.Timedelta(weeks=test_weeks)
    return sessions[sessions["date"] <= cutoff], sessions[sessions["date"] > cutoff]


def evaluate(sessions: pd.DataFrame, k: int = 10, test_weeks: int = 4,
             models: dict | None = None) -> pd.DataFrame:
    """Precision@k, recall@k, hit rate and catalogue coverage on titles users *newly* watched
    in the test weeks (titles already watched in training don't count as a success)."""
    train, test = time_split(sessions, test_weeks)
    inter = build_interactions(train)
    test_inter = build_interactions(test, users=inter.users, titles=inter.titles)
    unseen = test_inter.matrix.astype(bool).astype(float) - test_inter.matrix.astype(bool).multiply(inter.matrix.astype(bool)).astype(float)
    new = sparse.csr_matrix(unseen)
    new.eliminate_zeros()
    eval_rows = np.where(np.diff(new.indptr) > 0)[0]
    if len(eval_rows) == 0:
        raise ValueError("No user watched a new, known title in the test period.")

    models = models or {"popularity": Popularity(), "item_knn": ItemKNN()}
    out = []
    for name, model in models.items():
        model.fit(inter)
        hits = precision = recall = 0.0
        recommended = set()
        for batch in np.array_split(eval_rows, max(1, len(eval_rows) // 2000)):
            scores = model.score(batch)
            seen = inter.matrix[batch].toarray() > 0
            scores[seen] = -np.inf
            top = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
            truth = new[batch].toarray() > 0
            got = np.take_along_axis(truth, top, axis=1).sum(axis=1)
            n_true = truth.sum(axis=1)
            precision += (got / k).sum()
            recall += (got / n_true).sum()
            hits += (got > 0).sum()
            recommended.update(top.ravel().tolist())
        n = len(eval_rows)
        out.append({"model": name, "users_evaluated": n, f"precision@{k}": precision / n,
                    f"recall@{k}": recall / n, f"hit_rate@{k}": hits / n,
                    "catalogue_coverage": len(recommended) / len(inter.titles)})
    return pd.DataFrame(out)


def weighted_rating(ratings: pd.DataFrame, quantile: float = 0.9) -> pd.DataFrame:
    """IMDb-style weighted rating, kept from the original notebook, at show level."""
    g = ratings.groupby("program_name", observed=True)["rating"].agg(["mean", "count"])
    c, m = g["mean"].mean(), g["count"].quantile(quantile)
    q = g[g["count"] >= m].copy()
    q["score"] = q["count"] / (q["count"] + m) * q["mean"] + m / (q["count"] + m) * c
    return q.sort_values("score", ascending=False)
