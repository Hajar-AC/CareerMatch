"""Interface commune à tous les recommandeurs."""
from __future__ import annotations

import numpy as np

from ..onet import OnetCatalog
from ..profile import Profile


class Recommender:
    name = "base"
    family = ""
    description = ""

    def fit(self, cat: OnetCatalog, train_profiles=None, train_labels=None, val=None):
        return self

    def score(self, profiles: list[Profile]) -> np.ndarray:
        """Matrice (n_profils, n_métiers) : plus le score est haut, mieux c'est."""
        raise NotImplementedError


def zscore(s: np.ndarray) -> np.ndarray:
    mu = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True) + 1e-9
    return (s - mu) / sd


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
