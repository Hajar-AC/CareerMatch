"""Métriques de recommandation top-K : HitRate, Precision, Recall, NDCG, MRR, MAP, couverture."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import K_VALUES


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    part = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(part, order, axis=1)


def first_rank_distribution(g: int, e: int, r: int) -> np.ndarray:
    """Loi du rang du premier métier pertinent quand les ex aequo sont départagés au hasard.
    g : métiers strictement mieux classés ; e : taille du groupe d'ex aequo ;
    r : nombre de métiers pertinents dans ce groupe. Renvoie P(rang = g + j), j = 1..e."""
    p = np.zeros(e - r + 1)
    p[0] = r / e
    for j in range(1, e - r + 1):
        p[j] = p[j - 1] * (e - j - r + 1) / (e - j)
    return p


def per_query(scores: np.ndarray, relevance: list[dict[int, int]], ks=K_VALUES) -> pd.DataFrame:
    kmax = max(ks)
    top = topk(scores, kmax)
    rows = []
    for q, rel in enumerate(relevance):
        # rang (1-based) du premier métier pertinent, sur tout le catalogue
        rel_idx = np.fromiter(rel.keys(), dtype=int)
        s = scores[q]
        best_rel_score = s[rel_idx].max()
        g = int((s > best_rel_score).sum())
        e = int((s == best_rel_score).sum())
        n_tie_rel = int((s[rel_idx] == best_rel_score).sum())
        if e == 1:
            mrr, exp_rank = 1.0 / (g + 1), g + 1.0
        else:   # ex aequo : espérance sous un départage aléatoire
            pr = first_rank_distribution(g, e, n_tie_rel)
            pos = g + np.arange(1, len(pr) + 1)
            mrr, exp_rank = float((pr / pos).sum()), float((pr * pos).sum())
        gains = np.array([rel.get(int(j), 0) for j in top[q]], dtype=float)
        ideal = np.sort(np.fromiter(rel.values(), dtype=float))[::-1]
        r = {"MRR": mrr, "rank": exp_rank, "g": g, "e": e, "r_tie": n_tie_rel}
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
    out = pq.drop(columns=["rank", "g", "e", "r_tie"], errors="ignore").mean().to_dict()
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


def to_groups(scores: np.ndarray, relevance: list[dict[int, int]], groups: np.ndarray):
    """Ramène un classement de métiers à un classement de groupes O*NET.

    Score d'un groupe = meilleur score de ses métiers ; pertinence d'un groupe = meilleure
    pertinence de ses métiers. Recommander « Computer Programmers » à un
    « Software Developer » compte alors comme un succès au niveau du groupe détaillé.
    """
    uniq, gid = np.unique(groups, return_inverse=True)
    order = np.argsort(gid, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(gid[order])) + 1]
    G = np.maximum.reduceat(scores[:, order], starts, axis=1)
    rel_g = []
    for rel in relevance:
        d: dict[int, int] = {}
        for o, g in rel.items():
            k = int(gid[o])
            d[k] = max(d.get(k, 0), g)
        rel_g.append(d)
    return G, rel_g, len(uniq)
