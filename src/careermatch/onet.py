"""Catalogue des métiers O*NET : vecteurs métiers, technologies, textes.

Tout ce qui est construit ici vient UNIQUEMENT d'O*NET 31.0.
"""
from __future__ import annotations

from collections import defaultdict
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .text import ONET_SKILLS_35, norm_skill, tokens

MAX_ITEMS_PER_SKILL = 40   # une compétence qui touche trop de technologies est trop vague


def _split(v) -> list[str]:
    if v is None or (isinstance(v, float) and v != v):
        return []
    return [x.strip() for x in str(v).split(";") if x.strip()]


class OnetCatalog:
    """Les 910 métiers O*NET éligibles à la recommandation."""

    def __init__(self):
        occ = pd.read_parquet(config.ONET_OCCUPATIONS)
        vec = pd.read_parquet(config.ONET_VECTORS)
        occ = occ[occ["recommendation_eligible"]].set_index("onet_soc_code")
        vec = vec.set_index("onet_soc_code")
        self.codes: list[str] = list(vec.index)
        self.occ = occ.loc[self.codes].reset_index()
        self.code_to_idx = {c: i for i, c in enumerate(self.codes)}
        self.titles = self.occ["title"].tolist()
        self.n = len(self.codes)

        # --- Vecteurs métiers : 35 compétences O*NET (importance x niveau, normalisés)
        comp_cols = ["comp_" + s.lower().replace(" ", "_") for s in ONET_SKILLS_35]
        self.comp = vec[comp_cols].to_numpy(dtype=np.float32)

        # --- Technologies O*NET (Technology Skills) : les « items » du filtrage collaboratif
        self.item_names: list[str] = []
        self.item_display: list[str] = []
        item_idx: dict[str, int] = {}
        rows, cols, vals = [], [], []
        for i, r in self.occ.iterrows():
            hot = {norm_skill(x) for x in _split(r["hot_technologies"])}
            dem = {norm_skill(x) for x in _split(r["in_demand_technologies"])}
            seen = set()
            for raw in _split(r["software_skills"]):
                key = norm_skill(raw)
                if not key or key in seen:
                    continue
                seen.add(key)
                if key not in item_idx:
                    item_idx[key] = len(self.item_names)
                    self.item_names.append(key)
                    self.item_display.append(raw)
                rows.append(i)
                cols.append(item_idx[key])
                vals.append(1.0 + (key in hot) + (key in dem))
        self.item_idx = item_idx
        self.n_items = len(self.item_names)
        # Matrice d'interactions implicites métiers x technologies (le « R » du CF)
        self.R = sp.csr_matrix((vals, (rows, cols)), shape=(self.n, self.n_items), dtype=np.float32)

        self._token_index: dict[str, set[int]] = defaultdict(set)
        self.item_tokens = []
        for j, name in enumerate(self.item_names):
            tk = tokens(name)
            self.item_tokens.append(tk)
            for t in tk:
                self._token_index[t].add(j)
        self.item_popularity = np.asarray((self.R > 0).sum(axis=0)).ravel()

        # --- Compétences génériques détaillées (importance 1-5) pour les explications
        sk = pd.read_parquet(config.ONET_SKILLS)
        sk = sk[sk["onet_soc_code"].isin(self.code_to_idx)]
        imp = sk.pivot_table(index="onet_soc_code", columns="skill_name", values="importance", aggfunc="mean")
        self.importance = imp.reindex(index=self.codes, columns=ONET_SKILLS_35).fillna(0).to_numpy(np.float32)

    # ------------------------------------------------------------------
    def match_skill(self, skill: str) -> list[int]:
        """Technologies O*NET correspondant à une compétence libre (inclusion de tokens)."""
        tk = tokens(skill)
        if not tk:
            return []
        key = norm_skill(skill)
        if key in self.item_idx:
            return [self.item_idx[key]]
        cand = None
        for t in tk:
            s = self._token_index.get(t)
            if not s:
                return []
            cand = set(s) if cand is None else cand & s
            if not cand:
                return []
        if len(cand) > MAX_ITEMS_PER_SKILL:
            return []
        return sorted(cand)

    @cached_property
    def documents(self) -> list[str]:
        """Texte d'un métier pour le modèle de contenu TF-IDF."""
        docs = []
        for i, r in self.occ.iterrows():
            techs = " ; ".join(self.item_names[j] for j in self.R[i].indices)
            top = [ONET_SKILLS_35[k] for k in np.argsort(-self.importance[i])[:10]]
            docs.append(" ".join([
                (r["title"] + " ") * 3,
                str(r["description"] or ""),
                techs,
                " ".join(top).lower(),
            ]).lower())
        return docs

    @cached_property
    def major_group(self) -> np.ndarray:
        return np.array([c[:2] for c in self.codes])

    @cached_property
    def broad_group(self) -> np.ndarray:
        # ex. 15-125 : groupe « Software and Web Developers »
        return np.array([c[:6] for c in self.codes])
