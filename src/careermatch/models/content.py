"""Filtrage basé sur le contenu (content-based).

* TfidfContent      : similarité cosinus TF-IDF entre le texte du candidat et la fiche O*NET
                      (titre, description, technologies, compétences clés).
* CompetencyContent : similarité entre vecteur candidat et vecteur métier dans l'espace
                      des 35 compétences O*NET. Le candidat est projeté dans cet espace via
                      ses soft skills et via ses technologies (profil de compétences moyen
                      des métiers O*NET qui utilisent chaque technologie).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..profile import generic_matrix, items_matrix
from .base import Recommender, l2norm


class TfidfContent(Recommender):
    name = "cb_tfidf"
    family = "Content-based"
    description = "TF-IDF (mots + bigrammes) candidat vs fiche métier O*NET, normalisation de longueur pivotée."

    def __init__(self, length_exponent: float = 0.5):
        # 1.0 = cosinus classique ; < 1 réduit la pénalité des fiches longues (Software Developers
        # liste 430 technologies). Valeur choisie sur la validation O*NET (pseudo-candidats).
        self.gamma = length_exponent

    def fit(self, cat, *a, **k):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, norm=None,
                                   token_pattern=r"(?u)[a-z0-9+#.]{1,}")
        M = self.vec.fit_transform(cat.documents)
        norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) + 1e-9
        self.M = (sp.diags(1.0 / norms ** self.gamma) @ M).tocsr()
        return self

    def score(self, profiles):
        X = normalize(self.vec.transform([p.text for p in profiles]))
        return (X @ self.M.T).toarray().astype(np.float32)


class CompetencyContent(Recommender):
    name = "cb_competences"
    family = "Content-based"
    description = "Cosinus dans l'espace des 35 compétences O*NET (vecteur candidat vs vecteur métier)."

    def fit(self, cat, *a, **k):
        self.n_items = cat.n_items
        Rb = normalize(cat.R, norm="l1", axis=0)               # chaque techno -> moyenne des métiers
        self.item_comp = (Rb.T @ cat.comp).astype(np.float32)   # (items, 35)
        self.mu = cat.comp.mean(axis=0)
        self.occ = l2norm(cat.comp - self.mu)
        self.imp_mean = cat.importance.mean(axis=0)
        return self

    def candidate_vectors(self, profiles):
        X = normalize(items_matrix(profiles, self.n_items), norm="l1")
        tech = np.asarray(X @ self.item_comp)
        G = generic_matrix(profiles)
        gen = G * (self.mu.max() / 1.0)                     # soft skills -> niveau typique
        has_t = (X.getnnz(axis=1) > 0)[:, None]
        has_g = (G.sum(axis=1) > 0)[:, None]
        v = np.where(has_t, l2norm(tech - self.mu), 0) * 1.0 + \
            np.where(has_g, l2norm(gen - gen.mean(axis=1, keepdims=True)), 0) * 0.5
        return v.astype(np.float32)

    def score(self, profiles):
        return l2norm(self.candidate_vectors(profiles)) @ self.occ.T
