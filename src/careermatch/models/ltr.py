"""Machine learning : learning-to-rank (LightGBM LambdaMART) en 2e étage.

1er étage : le TF-IDF (content-based) sélectionne les 50 meilleurs métiers.
2e étage  : LightGBM LambdaRank ré-ordonne ces 50 métiers à partir de caractéristiques
            (scores et rangs de chaque modèle, recouvrement de technologies,
            adéquation des compétences, popularité O*NET...).
Entraîné sur des pseudo-candidats O*NET, arrêt précoce sur un autre lot O*NET.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..profile import generic_matrix, items_matrix
from .base import Recommender, zscore
from .hybrid import WeightedHybrid

POOL = 50


class LambdaMARTRanker(Recommender):
    name = "ml_lambdamart"
    family = "Machine learning (LTR)"
    description = "LightGBM LambdaMART : ré-ordonne le top-50 du TF-IDF avec les signaux de toutes les méthodes."

    def __init__(self, hybrid: WeightedHybrid, pool: int = POOL, seed: int = 0, stage1: str = "cb_tfidf"):
        # stage1 : modèle qui sélectionne les candidats-métiers à ré-ordonner
        # ("cb_tfidf" ou "hybrid")
        self.hybrid, self.pool, self.seed, self.stage1 = hybrid, pool, seed, stage1

    # ------------------------------------------------------------------
    def fit_static(self, cat):
        self.cat = cat
        R = cat.R.tocsr()
        self.occ_bin = (R > 0).astype(np.float32).T.tocsr()          # items x métiers
        self.occ_nitems = np.log1p(np.asarray((R > 0).sum(axis=1)).ravel())
        self.importance = cat.importance / 5.0
        occ = cat.occ
        self.occ_demand = np.log1p(occ["in_demand_technologies_count"].fillna(0).to_numpy(float))
        self.occ_hot = np.log1p(occ["hot_technologies_count"].fillna(0).to_numpy(float))

    def features(self, profiles, Z=None):
        if Z is None:
            Z = self.hybrid.component_scores(profiles)
        H = self.hybrid.combine(Z)
        n = len(profiles)
        names = [m.name for m in self.hybrid.components]
        first = Z[names.index(self.stage1)] if self.stage1 in names else H
        pool = np.argpartition(-first, self.pool, axis=1)[:, : self.pool]
        rows = np.repeat(np.arange(n), self.pool)
        cols = pool.ravel()
        feats = {"hybrid": H[rows, cols]}
        for m, z in zip(self.hybrid.components, Z):
            feats[f"z_{m.name}"] = z[rows, cols]
            ranks = (-z).argsort(axis=1).argsort(axis=1)
            feats[f"rank_{m.name}"] = np.log1p(ranks[rows, cols])
        X = items_matrix(profiles, self.cat.n_items)
        cover = (X @ self.occ_bin).toarray()                         # poids des technos couvertes
        nb = ((X > 0).astype(np.float32) @ self.occ_bin).toarray()
        tot = np.asarray(X.sum(axis=1)).ravel() + 1e-9
        G = generic_matrix(profiles)
        gfit = G @ self.importance.T / (G.sum(axis=1, keepdims=True) + 1e-9)
        feats["tech_cover_frac"] = (cover / tot[:, None])[rows, cols]
        feats["tech_cover_n"] = nb[rows, cols]
        feats["cand_n_tech"] = np.repeat(np.log1p((X > 0).sum(axis=1).A.ravel()), self.pool)
        feats["cand_n_generic"] = np.repeat(G.sum(axis=1), self.pool)
        feats["generic_fit"] = gfit[rows, cols]
        feats["occ_n_tech"] = self.occ_nitems[cols]
        feats["occ_demand"] = self.occ_demand[cols]
        feats["occ_hot"] = self.occ_hot[cols]
        return pd.DataFrame(feats), pool, H

    @staticmethod
    def _labels(pool, relevance):
        return np.array([[rel.get(int(j), 0) for j in row] for row, rel in zip(pool, relevance)]).ravel()

    def fit(self, cat, train_profiles=None, train_labels=None, val=None,
            train_relevance=None, Z_train=None, Z_val=None):
        self.fit_static(cat)
        Xtr, pool_tr, _ = self.features(train_profiles, Z_train)
        ytr = self._labels(pool_tr, train_relevance)
        vp, vr = val
        Xva, pool_va, _ = self.features(vp, Z_val)
        yva = self._labels(pool_va, vr)
        gtr = [self.pool] * len(train_profiles)
        gva = [self.pool] * len(vp)
        self.model = lgb.LGBMRanker(
            objective="lambdarank", n_estimators=600, learning_rate=0.05, num_leaves=31,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            label_gain=[0, 1, 3, 7], random_state=self.seed, verbose=-1)
        self.model.fit(Xtr, ytr, group=gtr, eval_X=(Xva,), eval_y=(yva,), eval_group=[gva],
                       eval_at=[10], callbacks=[lgb.early_stopping(40, verbose=False)])
        self.feature_names = list(Xtr.columns)
        return self

    def score(self, profiles, Z=None):
        if Z is None:
            Z = self.hybrid.component_scores(profiles)
        F, pool, H = self.features(profiles, Z)
        s = self.model.predict(F).reshape(len(profiles), self.pool)
        names = [m.name for m in self.hybrid.components]
        base = Z[names.index(self.stage1)] if self.stage1 in names else H
        out = base - 1e3                                # hors du top-50 : ordre du 1er étage
        rows = np.arange(len(profiles))[:, None]
        out[rows, pool] = s + 1e3
        return out.astype(np.float32)

    def feature_importance(self):
        imp = self.model.booster_.feature_importance("gain")
        return dict(sorted(zip(self.feature_names, (imp / imp.sum()).round(4)), key=lambda x: -x[1]))
