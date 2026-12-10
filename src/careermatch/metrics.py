"""Métriques de recommandation top-K : HitRate, Precision, Recall, NDCG, MRR, MAP, couverture."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import K_VALUES


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def per_query(scores: np.ndarray, relevance: list[dict[int, int]], ks=K_VALUES) -> pd.DataFrame:
    kmax = max(ks)
    top = topk(scores, kmax)
    rows = []
    for q, rel in enumerate(relevance):
        # rang (1-based) du premier métier pertinent, sur tout le catalogue
        rel_idx = np.fromiter(rel.keys(), dtype=int)
        s = scores[q]
        best_rel_score = s[rel_idx].max()
        first_rank = int((s > best_rel_score).sum()) + 1
        gains = np.array([rel.get(int(j), 0) for j in top[q]], dtype=float)
        ideal = np.sort(np.fromiter(rel.values(), dtype=float))[::-1]
        r = {"MRR": 1.0 / first_rank, "rank": first_rank}
        n_rel = len(rel)
        hits_bin = (gains > 0).astype(float)
        ap = np.cumsum(hits_bin) / np.arange(1, kmax + 1)
        r["MAP@10"] = float((ap[:10] * hits_bin[:10]).sum() / min(n_rel, 10))
        for k in ks:
            g = gains[:k]
            disc = 1.0 / np.log2(np.arange(2, k + 2))
            dcg = ((2 ** g - 1) * disc).sum()
            idcg = ((2 ** ideal[:k] - 1) * disc[: len(ideal[:k])]).sum()
            r[f"NDCG@{k}"] = dcg / idcg if idcg > 0 else 0.0
            r[f"HR@{k}"] = float(hits_bin[:k].any())
            r[f"Recall@{k}"] = hits_bin[:k].sum() / n_rel
            r[f"P@{k}"] = hits_bin[:k].sum() / k
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(pq: pd.DataFrame, scores: np.ndarray | None = None, n_boot: int = 300, seed: int = 0,
              top10: np.ndarray | None = None, n_items: int | None = None) -> dict:
    out = pq.drop(columns=["rank"]).mean().to_dict()
    out["rang_median"] = float(pq["rank"].median())
    if top10 is None:
        top10 = topk(scores, 10)
        n_items = scores.shape[1]
    out["Couverture@10"] = len(np.unique(top10)) / n_items
    rng = np.random.default_rng(seed)
    n = len(pq)
    for m in ("NDCG@10", "MRR"):
        v = pq[m].to_numpy()
        boots = [v[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
        out[f"{m}_IC95"] = f"[{np.percentile(boots, 2.5):.3f}-{np.percentile(boots, 97.5):.3f}]"
    return out
