"""Vecteur candidat : projette une liste de compétences libres dans l'espace O*NET.

Le même code sert pour les candidats JTH (évaluation), les pseudo-candidats O*NET
(entraînement) et les utilisateurs de l'application.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .onet import OnetCatalog
from .text import ONET_SKILLS_35, generic_to_onet, norm_skill

SKILL_POS = {s: i for i, s in enumerate(ONET_SKILLS_35)}


@dataclass
class Profile:
    skills: list[str]
    items: dict[int, float] = field(default_factory=dict)   # technologies O*NET reconnues
    generic: np.ndarray = None                               # 35 compétences O*NET (0/1)
    matched: dict[str, list[int]] = field(default_factory=dict)
    pid: str = ""

    @property
    def text(self) -> str:
        return " ; ".join(self.skills)


def build_profile(skills: list[str], cat: OnetCatalog, pid: str = "") -> Profile:
    skills = list(dict.fromkeys(norm_skill(s) for s in skills if s and norm_skill(s)))
    items: dict[int, float] = {}
    matched = {}
    generic = np.zeros(len(ONET_SKILLS_35), dtype=np.float32)
    for s in skills:
        g = generic_to_onet(s)
        for name in g:
            generic[SKILL_POS[name]] = 1.0
        if g:   # compétence transverse : on ne la rapproche pas d'un logiciel
            continue
        m = cat.match_skill(s)
        if m:
            matched[s] = m
            w = 1.0 / len(m)
            for j in m:
                items[j] = max(items.get(j, 0.0), w)
    return Profile(skills=skills, items=items, generic=generic, matched=matched, pid=pid)


def items_matrix(profiles: list[Profile], n_items: int) -> sp.csr_matrix:
    rows, cols, vals = [], [], []
    for i, p in enumerate(profiles):
        for j, w in p.items.items():
            rows.append(i); cols.append(j); vals.append(w)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(profiles), n_items), dtype=np.float32)


def generic_matrix(profiles: list[Profile]) -> np.ndarray:
    return np.stack([p.generic for p in profiles]).astype(np.float32)
