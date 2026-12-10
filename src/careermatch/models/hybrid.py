"""Système hybride : combinaison pondérée (z-scores) des recommandeurs de base.

Les poids sont appris par recherche aléatoire sur des pseudo-candidats O*NET
(jamais sur JTH).
"""
from __future__ import annotations

import numpy as np

from .base import Recommender, zscore


def fast_ndcg10(S: np.ndarray, labels: np.ndarray) -> float:
    """NDCG@10 avec un seul métier pertinent (étiquette O*NET) — version vectorisée."""
    lab = S[np.arange(len(labels)), labels][:, None]
    rank = (S > lab).sum(axis=1) + 1
    return float(np.where(rank <= 10, 1.0 / np.log2(rank + 1), 0.0).mean())


class WeightedHybrid(Recommender):
    name = "hybrid_weighted"
    family = "Hybride"
    description = "Somme pondérée des scores normalisés (CB + CF + DL + popularité), poids appris sur O*NET."

    def __init__(self, components: list[Recommender], n_trials: int = 400, seed: int = 0):
        self.components = components
        self.n_trials, self.seed = n_trials, seed
        self.weights = None

    def component_scores(self, profiles):
        return [zscore(m.score(profiles)) for m in self.components]

    def fit(self, cat, train_profiles=None, train_labels=None, val=None, cached=None):
        Z = cached if cached is not None else self.component_scores(train_profiles)
        rng = np.random.default_rng(self.seed)
        if len(train_labels) > 8000:      # sous-échantillon pour accélérer la recherche
            sub = rng.choice(len(train_labels), 8000, replace=False)
            Z = [z[sub] for z in Z]
            train_labels = np.asarray(train_labels)[sub]
        m = len(Z)
        best_w, best = None, -1
        trials = [np.eye(m)[i] for i in range(m)] + [np.ones(m) / m]
        trials += list(rng.dirichlet(np.ones(m) * 0.7, size=self.n_trials))
        for w in trials:
            s = fast_ndcg10(sum(wi * z for wi, z in zip(w, Z)), train_labels)
            if s > best:
                best, best_w = s, w
        # affinage local
        step = 0.1
        for _ in range(60):
            improved = False
            for i in range(m):
                for d in (+step, -step):
                    w = best_w.copy(); w[i] = max(0.0, w[i] + d)
                    if w.sum() == 0:
                        continue
                    w = w / w.sum()
                    s = fast_ndcg10(sum(wi * z for wi, z in zip(w, Z)), train_labels)
                    if s > best + 1e-6:
                        best, best_w, improved = s, w, True
            if not improved:
                step /= 2
                if step < 0.005:
                    break
        self.weights = best_w
        self.train_ndcg10 = best
        return self

    def combine(self, Z):
        return sum(w * z for w, z in zip(self.weights, Z)).astype(np.float32)

    def score(self, profiles):
        return self.combine(self.component_scores(profiles))

    def weight_table(self):
        return {m.name: round(float(w), 3) for m, w in zip(self.components, self.weights)}
