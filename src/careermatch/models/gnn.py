"""Réseau de graphes (GNN) : LightGCN sur le graphe hétérogène O*NET.

Nœuds : 910 métiers, 8 645 technologies, 35 compétences.
Arêtes : métier–technologie (poids R_oj = 1 + hot + in demand) et
         métier–compétence (importance O*NET >= 3, poids = importance / 5).

Apprentissage par prédiction de liens (perte BPR à deux termes) : un métier doit être
plus proche de ses items que d'items tirés au hasard, et un item plus proche de ses
métiers que de métiers tirés au hasard. AUCUN pseudo-candidat n'est
utilisé : le modèle apprend seulement la structure du graphe O*NET (cf. Afoudi et al.,
2023, prédiction de liens dans un graphe hétérogène ; He et al., 2020, LightGCN).

Un candidat est un nouveau nœud relié à ses technologies et compétences : son embedding
est la moyenne pondérée des embeddings (après propagation) de ses items.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from ..onet import OnetCatalog
from ..profile import generic_matrix, items_matrix
from .base import Recommender
from .hybrid import fast_ndcg10

SKILL_MIN_IMPORTANCE = 3.0


class LightGCN(Recommender):
    name = "gnn_lightgcn"
    family = "Graph neural network"
    description = "LightGCN sur le graphe métiers–technologies–compétences O*NET (prédiction de liens)."

    def __init__(self, dim=64, layers=2, epochs=60, lr=0.01, reg=1e-4, batch=4096,
                 scoring="cos", seed=0):
        self.dim, self.layers, self.epochs, self.lr = dim, layers, epochs, lr
        self.reg, self.batch, self.scoring, self.seed = reg, batch, scoring, seed
        self.history = []

    # ------------------------------------------------------------------
    def _graph(self, cat: OnetCatalog):
        n_o, n_t, n_s = cat.n, cat.n_items, cat.importance.shape[1]
        self.n_o, self.n_t, self.n_s = n_o, n_t, n_s
        R = cat.R.tocoo()
        imp = cat.importance
        so, ss = np.nonzero(imp >= SKILL_MIN_IMPORTANCE)
        rows = np.concatenate([R.row, so])
        cols = np.concatenate([n_o + R.col, n_o + n_t + ss])
        vals = np.concatenate([R.data, imp[so, ss] / 5.0]).astype(np.float32)
        self.pos_o, self.pos_i = rows, cols - n_o          # arêtes positives (item indexé 0..n_t+n_s)
        n = n_o + n_t + n_s
        A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n))
        A = (A + A.T).tocsr()
        deg = np.asarray(A.sum(axis=1)).ravel()
        dinv = np.where(deg > 0, deg ** -0.5, 0.0)
        An = (sp.diags(dinv) @ A @ sp.diags(dinv)).tocoo()
        idx = torch.tensor(np.vstack([An.row, An.col]), dtype=torch.long)
        self.A = torch.sparse_coo_tensor(idx, torch.tensor(An.data, dtype=torch.float32), (n, n)).coalesce()
        self.n_nodes = n

    def _propagate(self, E0):
        out, E = [E0], E0
        for _ in range(self.layers):
            E = torch.sparse.mm(self.A, E)
            out.append(E)
        return torch.stack(out).mean(0)

    def _split(self, E):
        return E[: self.n_o], E[self.n_o:]

    # ------------------------------------------------------------------
    def fit(self, cat, train_profiles=None, train_labels=None, val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._graph(cat)
        self.E0 = torch.nn.Parameter(torch.randn(self.n_nodes, self.dim) * 0.1)
        opt = torch.optim.Adam([self.E0], lr=self.lr)
        n_items = self.n_t + self.n_s
        n_pos = len(self.pos_o)
        best, best_state = -1.0, None
        for ep in range(1, self.epochs + 1):
            perm = rng.permutation(n_pos)
            tot = 0.0
            for s in range(0, n_pos, self.batch):
                b = perm[s:s + self.batch]
                o = torch.from_numpy(self.pos_o[b]).long()
                i = torch.from_numpy(self.pos_i[b]).long()
                j = torch.from_numpy(rng.integers(0, n_items, len(b))).long()
                o2 = torch.from_numpy(rng.integers(0, self.n_o, len(b))).long()
                Eo, Ei = self._split(self._propagate(self.E0))
                xo, xi, xj, xo2 = Eo[o], Ei[i], Ei[j], Eo[o2]
                ls = torch.nn.functional.logsigmoid
                # (1) pour un métier : ses items avant des items au hasard
                # (2) pour un item : ses métiers avant des métiers au hasard (tâche utile ici)
                loss = -ls((xo * xi).sum(1) - (xo * xj).sum(1)).mean() \
                       - ls((xi * xo).sum(1) - (xi * xo2).sum(1)).mean()
                e0 = self.E0[o].pow(2).sum(1) + self.E0[self.n_o + i].pow(2).sum(1) \
                     + self.E0[self.n_o + j].pow(2).sum(1) + self.E0[o2].pow(2).sum(1)
                loss = loss + self.reg * e0.mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b)
            if val is not None and (ep % 5 == 0 or ep == self.epochs):
                self._cache()
                vp, vy = val
                nd = fast_ndcg10(self.score(vp), vy)
                self.history.append({"epoch": ep, "loss": tot / n_pos, "val_ndcg10": nd})
                if nd > best:
                    best, best_state = nd, self.E0.detach().clone()
        if best_state is not None:
            self.E0 = torch.nn.Parameter(best_state)
        self.best_val = best
        self._cache()
        return self

    @torch.no_grad()
    def _cache(self):
        E = self._propagate(self.E0.detach())
        Eo, Ei = self._split(E)
        self.occ_emb = Eo.numpy().astype(np.float32)
        self.item_emb = Ei.numpy().astype(np.float32)        # technologies puis compétences

    def candidate_vectors(self, profiles):
        X = items_matrix(profiles, self.n_t)
        G = generic_matrix(profiles)
        W = sp.hstack([X, sp.csr_matrix(G)]).tocsr()
        tot = np.asarray(W.sum(axis=1)).ravel() + 1e-9
        return np.asarray(W @ self.item_emb) / tot[:, None]

    def score(self, profiles):
        U = self.candidate_vectors(profiles)
        O = self.occ_emb
        if self.scoring == "cos":
            U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9)
            O = O / (np.linalg.norm(O, axis=1, keepdims=True) + 1e-9)
        return (U @ O.T).astype(np.float32)

    # pour la sérialisation (joblib) : on ne garde pas la matrice creuse torch
    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("A", None); d.pop("E0", None)
        return d
