"""Pseudo-candidats générés à partir d'O*NET (données d'ENTRAÎNEMENT).

O*NET ne contient pas de candidats. Pour entraîner les modèles supervisés (deep learning,
learning-to-rank) et régler l'hybride, on simule des profils : pour chaque métier, on tire
au hasard quelques-unes de ses technologies (les « hot / in-demand » plus souvent) et
quelques-unes de ses compétences importantes, plus un peu de bruit. Le métier d'origine
est l'étiquette. Aucune donnée JTH n'intervient.
"""
from __future__ import annotations

import numpy as np

from .onet import OnetCatalog
from .profile import Profile
from .text import ONET_SKILLS_35


def occupation_counts(cat: OnetCatalog, per_occupation: int, demand_weighted: bool,
                      min_per_occ: int = 10) -> np.ndarray:
    """Nombre de pseudo-candidats par métier. Si demand_weighted, la population simulée
    suit la demande du marché mesurée par O*NET (technologies in-demand / hot)."""
    if not demand_weighted:
        return np.full(cat.n, per_occupation)
    occ = cat.occ
    w = (1 + occ["in_demand_technologies_count"].fillna(0).to_numpy(float)
         + 0.5 * occ["hot_technologies_count"].fillna(0).to_numpy(float)) ** 1.5
    min_per_occ = max(1, min(min_per_occ, per_occupation // 2))
    total = per_occupation * cat.n
    extra = total - min_per_occ * cat.n
    return (min_per_occ + np.round(extra * w / w.sum())).astype(int)


# « Domain randomization » : un vrai CV cite surtout des outils très répandus
# (python, git, sql...). Pour chaque pseudo-candidat on tire au hasard l'intensité de
# cette préférence : poids d'une technologie ∝ (nb de métiers O*NET qui l'utilisent)^exposant.
POP_EXPONENTS = (0.5,)   # v3 testait (0.5, 1.0, 1.5) : moins bon, voir reports/ablation.md


def generate(cat: OnetCatalog, per_occupation: int = 150, seed: int = 0,
             demand_weighted: bool = True, pop_exponents=POP_EXPONENTS):
    rng = np.random.default_rng(seed)
    counts = occupation_counts(cat, per_occupation, demand_weighted)
    base_pop = cat.item_popularity + 1.0
    common_items = np.argsort(-cat.item_popularity)[:60]
    profiles, labels = [], []
    for o in range(cat.n):
        row = cat.R[o]
        idx, val = row.indices, row.data
        ws = []
        if len(idx):
            for e in pop_exponents:
                w = (val ** 2) * base_pop[idx] ** e
                ws.append(w / w.sum())
        imp = cat.importance[o]
        top = np.argsort(-imp)[:12]
        pg = imp[top] ** 2
        pg = pg / pg.sum() if pg.sum() > 0 else None
        for _ in range(counts[o]):
            items = {}
            if len(idx):
                k = int(rng.integers(2, 13))
                k = min(k, len(idx))
                w = ws[int(rng.integers(len(ws)))]
                for j in rng.choice(idx, size=k, replace=False, p=w):
                    items[int(j)] = 1.0
            if rng.random() < 0.5:   # bruit : outils courants sans rapport au métier
                for j in rng.choice(common_items, size=int(rng.integers(1, 4)), replace=False):
                    items.setdefault(int(j), 1.0)
            generic = np.zeros(len(ONET_SKILLS_35), dtype=np.float32)
            if pg is not None:
                g = int(rng.integers(0, 5))
                if g:
                    generic[rng.choice(top, size=g, replace=False, p=pg)] = 1.0
            if rng.random() < 0.3:   # compétences transverses génériques
                generic[rng.choice(len(ONET_SKILLS_35), size=2, replace=False)] = 1.0
            if not items and not generic.any():
                generic[top[0]] = 1.0
            skills = [cat.item_names[j] for j in items] + \
                     [ONET_SKILLS_35[k].lower() for k in np.flatnonzero(generic)]
            profiles.append(Profile(skills=skills, items=items, generic=generic, pid=f"onet_{o}"))
            labels.append(o)
    order = rng.permutation(len(profiles))
    return [profiles[i] for i in order], np.asarray(labels)[order]


def relevance_from_labels(cat: OnetCatalog, labels: np.ndarray) -> list[dict[int, int]]:
    """Pertinence graduée : 3 = métier d'origine, 1 = même groupe O*NET détaillé."""
    by_broad: dict[str, list[int]] = {}
    for i, b in enumerate(cat.broad_group):
        by_broad.setdefault(b, []).append(i)
    rel = []
    for o in labels:
        d = {j: 1 for j in by_broad[cat.broad_group[o]]}
        d[int(o)] = 3
        rel.append(d)
    return rel
