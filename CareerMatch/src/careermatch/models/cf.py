"""Filtrage collaboratif (CF) sur la matrice d'interactions implicites O*NET.

O*NET ne contient pas d'historique utilisateur. On utilise donc la matrice
métiers x technologies (« le métier X utilise la technologie Y », pondérée par
hot/in-demand) comme matrice d'interactions implicites : les métiers jouent le rôle
des utilisateurs, les technologies celui des items. Le candidat est un nouvel
« utilisateur » dont on connaît quelques items.

* ItemKNNCF : CF à base de voisinage item-item. Deux technologies sont proches si
              elles sont utilisées par les mêmes métiers ; le profil du candidat est
              enrichi par les technologies voisines avant d'être comparé aux métiers.
* ALSCF     : factorisation matricielle implicite (ALS, Hu-Koren-Volinsky 2008).
              Le candidat est projeté dans l'espace latent par « fold-in ».
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from ..profile import items_matrix
from .base import Recommender, l2norm


class ItemKNNCF(Recommender):
    name = "cf_itemknn"
    family = "Collaborative filtering"
    description = "CF voisinage item-item (co-usage des technologies entre métiers O*NET)."

    def __init__(self, k_neighbors: int = 30, beta: float = 0.5, length_exponent: float = 0.9):
        self.k = k_neighbors
        self.beta = beta
        self.gamma = length_exponent     # choisi sur la validation O*NET

    def fit(self, cat, *a, **k):
        self.n_items = cat.n_items
        R = cat.R.tocsc().astype(np.float32)
        df = np.asarray((R > 0).sum(axis=0)).ravel()
        self.idf = np.log((cat.n + 1) / (df + 1)).astype(np.float32) + 1.0
        Rn = normalize(R, axis=0)                          # colonnes normées -> cosinus item-item
        S = (Rn.T @ Rn).tocsr()
        S.setdiag(0)
        S.eliminate_zeros()
        # on ne garde que les k plus proches voisins de chaque item
        rows, cols, vals = [], [], []
        for i in range(S.shape[0]):
            s, e = S.indptr[i], S.indptr[i + 1]
            if e == s:
                continue
            idx, v = S.indices[s:e], S.data[s:e]
            keep = np.argsort(-v)[: self.k]
            rows.extend([i] * len(keep)); cols.extend(idx[keep]); vals.extend(v[keep])
        self.S = sp.csr_matrix((vals, (rows, cols)), shape=S.shape, dtype=np.float32)
        O = sp.csr_matrix(cat.R.multiply(self.idf[None, :]))
        norms = np.sqrt(np.asarray(O.multiply(O).sum(axis=1)).ravel()) + 1e-9
        self.occ = (sp.diags(1.0 / norms ** self.gamma) @ O).tocsr()
        return self

    def score(self, profiles):
        X = items_matrix(profiles, self.n_items)
        Xe = X + self.beta * normalize(X @ self.S, norm="max")
        Xe = normalize(sp.csr_matrix(Xe.multiply(self.idf[None, :])))
        return (Xe @ self.occ.T).toarray().astype(np.float32)


class ALSCF(Recommender):
    name = "cf_als"
    family = "Collaborative filtering"
    description = "Factorisation matricielle implicite (ALS) métiers x technologies + fold-in du candidat."

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 10.0,
                 iterations: int = 12, seed: int = 0):
        self.f, self.reg, self.alpha, self.iters, self.seed = factors, reg, alpha, iterations, seed

    def _solve_side(self, C: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        """Met à jour les facteurs d'un côté (Hu et al.) : C contient les confiances-1."""
        YtY = Y.T @ Y
        lam = self.reg * np.eye(self.f, dtype=np.float32)
        X = np.zeros((C.shape[0], self.f), dtype=np.float32)
        for u in range(C.shape[0]):
            s, e = C.indptr[u], C.indptr[u + 1]
            if s == e:
                continue
            idx, c = C.indices[s:e], C.data[s:e]
            Yi = Y[idx]
            A = YtY + (Yi.T * c) @ Yi + lam
            b = (Yi.T * (1.0 + c)).sum(axis=1)
            X[u] = np.linalg.solve(A, b)
        return X

    def fit(self, cat, *a, **k):
        rng = np.random.default_rng(self.seed)
        self.n_items = cat.n_items
        C = (cat.R * self.alpha).tocsr().astype(np.float32)        # confiance - 1
        Ct = C.T.tocsr()
        self.U = (rng.standard_normal((cat.n, self.f)) * 0.01).astype(np.float32)
        self.V = (rng.standard_normal((cat.n_items, self.f)) * 0.01).astype(np.float32)
        for _ in range(self.iters):
            self.U = self._solve_side(C, self.V)
            self.V = self._solve_side(Ct, self.U)
        self.VtV = self.V.T @ self.V
        self.Un = l2norm(self.U)
        return self

    def user_factors(self, profiles) -> np.ndarray:
        X = items_matrix(profiles, self.n_items).tocsr()
        X.data = X.data * self.alpha * 3     # un candidat déclare peu d'items : confiance forte
        return self._solve_side(X, self.V)

    def score(self, profiles):
        return (l2norm(self.user_factors(profiles)) @ self.Un.T).astype(np.float32)
