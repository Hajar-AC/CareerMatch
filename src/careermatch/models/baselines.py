"""Références simples : hasard et popularité O*NET."""
from __future__ import annotations

import numpy as np

from .base import Recommender


class RandomRecommender(Recommender):
    name = "random"
    family = "Référence"
    description = "Ordre aléatoire des métiers (plancher)."

    def fit(self, cat, *a, **k):
        self.n = cat.n
        return self

    def score(self, profiles):
        rng = np.random.default_rng(0)
        return rng.random((len(profiles), self.n)).astype(np.float32)


class PopularityRecommender(Recommender):
    """Popularité calculée sur O*NET uniquement : nombre de technologies « in demand »
    (signal O*NET issu des offres d'emploi) et « hot ». Même liste pour tout le monde."""
    name = "popularity"
    family = "Popularité"
    description = "Métiers O*NET les plus demandés (technologies in-demand/hot), non personnalisé."

    def fit(self, cat, *a, **k):
        occ = cat.occ
        s = np.log1p(occ["in_demand_technologies_count"].fillna(0).to_numpy(float)) * 2 \
            + np.log1p(occ["hot_technologies_count"].fillna(0).to_numpy(float))
        self.prior = s.astype(np.float32)
        return self

    def score(self, profiles):
        return np.tile(self.prior, (len(profiles), 1))
