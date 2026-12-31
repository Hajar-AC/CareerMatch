"""Service de recommandation utilisé par l'API : charge les modèles une seule fois,
recommande des métiers O*NET et explique chaque recommandation."""
from __future__ import annotations

import json
from functools import cached_property

import joblib
import numpy as np
import pandas as pd

from . import config
from .jth import candidate_skills, load_role_map, roles_to_codes
from .metrics import topk
from .models.base import zscore
from .onet import OnetCatalog
from .app_skills import prepare_skills
from .profile import build_profile
from .text import ONET_SKILLS_35

LABELS = {
    "hybrid_weighted": "Hybride pondéré (recommandé)",
    "ml_lambdamart": "ML — LightGBM LambdaMART",
    "dl_two_tower": "Deep learning — two-tower",
    "gnn_lightgcn": "Réseau de graphes — LightGCN",
    "cf_itemknn": "Filtrage collaboratif — item-kNN",
    "cf_als": "Filtrage collaboratif — ALS",
    "cb_tfidf": "Content-based — TF-IDF",
    "cb_competences": "Content-based — 35 compétences O*NET",
    "popularity": "Popularité O*NET",
}
DEFAULT_MODEL = "hybrid_weighted"


class CareerService:
    def __init__(self):
        self.cat = OnetCatalog()
        bundle = joblib.load(config.ARTIFACTS / "models.joblib")
        self.models = bundle["models"]
        self.hyb = self.models["hybrid_weighted"]

    # ------------------------------------------------------------------
    def available_models(self):
        return [{"id": k, "label": v, "famille": self.models[k].family,
                 "description": self.models[k].description} for k, v in LABELS.items()]

    def recommend(self, skills: list[str], model: str = DEFAULT_MODEL, k: int = 10,
                  app_clean: bool = True) -> dict:
        """app_clean=True : équivalences de frameworks (application seulement).
        La démo JTH passe app_clean=False pour rester identique à l'évaluation."""
        if model not in LABELS:
            raise ValueError(f"Modèle inconnu : {model}")
        equiv, methods = {}, []
        if app_clean:
            skills, equiv, methods = prepare_skills(skills)
        p = build_profile(skills, self.cat)
        if not p.items and not p.generic.any():
            return {"profil": self._profile_info(p, equiv, methods), "recommandations": [],
                    "message": "Aucune compétence reconnue dans le vocabulaire O*NET."}
        Z = self.hyb.component_scores([p])
        if model == "ml_lambdamart":
            S = self.models[model].score([p], Z=Z)
        elif model == "hybrid_weighted":
            S = self.hyb.combine(Z)
        else:
            S = self.models[model].score([p])
        order = topk(S, k)[0]
        contrib = {c.name: z[0] for c, z in zip(self.hyb.components, Z)}
        recos = [self._explain(p, int(o), rank + 1, float(S[0, o]), contrib)
                 for rank, o in enumerate(order)]
        return {"modele": model, "profil": self._profile_info(p, equiv, methods), "recommandations": recos}

    def _profile_info(self, p, equiv=None, methods=None):
        equiv, methods = equiv or {}, methods or []
        disp = lambda key: self.cat.item_display[self.cat.item_idx[key]] if key in self.cat.item_idx else key
        return {
            "competences": p.skills,
            "technologies_reconnues": {s: [self.cat.item_display[j] for j in m[:3]]
                                       for s, m in p.matched.items()},
            "equivalences": {s: [disp(t) for t in ts] for s, ts in equiv.items()},
            "methodes": methods,
            "competences_onet": [ONET_SKILLS_35[i] for i in np.flatnonzero(p.generic)],
            "non_reconnues": [s for s in p.skills if s not in p.matched and s not in self._generic_names(p)],
        }

    @staticmethod
    def _generic_names(p):
        from .text import generic_to_onet
        return {s for s in p.skills if generic_to_onet(s)}

    def _explain(self, p, o, rank, score, contrib):
        cat = self.cat
        occ_items = set(cat.R[o].indices)
        matched = [s for s, js in p.matched.items() if occ_items & set(js)]
        imp = cat.importance[o]
        top_skills = [ONET_SKILLS_35[i] for i in np.argsort(-imp)[:8]]
        have = {ONET_SKILLS_35[i] for i in np.flatnonzero(p.generic)}
        row = cat.R[o]
        hot = [cat.item_display[j] for j, v in sorted(zip(row.indices, row.data), key=lambda x: -x[1])
               if j not in p.items][:6]
        return {
            "rang": rank,
            "code": cat.codes[o],
            "titre": cat.titles[o],
            "groupe": cat.occ.loc[o, "major_group_title"],
            "description": cat.occ.loc[o, "description"],
            "score": round(score, 4),
            "technologies_communes": matched,
            "competences_cles": [{"nom": s, "possedee": s in have} for s in top_skills],
            "technologies_a_acquerir": hot,
            "signaux": {k: round(float(v[o]), 2) for k, v in contrib.items()},
        }

    # ------------------------------------------------------------------ démo JTH
    @cached_property
    def jth_candidates(self) -> pd.DataFrame:
        df = pd.read_csv(config.JTH_CANDIDATES)
        role_map = load_role_map()
        df["codes"] = df["job_category"].apply(lambda v: roles_to_codes(v, role_map))
        return df[df["codes"].str.len() > 0].set_index("candidate_id")

    def jth_sample(self, n: int = 12, seed: int | None = None):
        df = self.jth_candidates.sample(n, random_state=seed)
        return [{"candidate_id": int(i), "job_category": r["job_category"],
                 "competences": candidate_skills(r)[:12]} for i, r in df.iterrows()]

    def jth_candidate(self, cid: int, model: str = DEFAULT_MODEL, k: int = 10):
        r = self.jth_candidates.loc[cid]
        res = self.recommend(candidate_skills(r), model, k, app_clean=False)
        truth = [c for c in r["codes"] if c in self.cat.code_to_idx]
        res["verite_terrain"] = {"job_category": r["job_category"],
                                 "metiers_onet": [{"code": c, "titre": self.cat.titles[self.cat.code_to_idx[c]]}
                                                  for c in truth]}
        for rec in res["recommandations"]:
            rec["correct"] = rec["code"] in truth
        return res

    def evaluation(self):
        out = {}
        f = config.REPORTS / "resultats_jth.csv"
        if f.exists():
            out["jth"] = json.loads(pd.read_csv(f).to_json(orient="records"))
        f = config.REPORTS / "validation_onet.csv"
        if f.exists():
            out["onet"] = json.loads(pd.read_csv(f).to_json(orient="records"))
        f = config.ARTIFACTS / "training_meta.json"
        if f.exists():
            out["entrainement"] = json.loads(f.read_text(encoding="utf-8"))
        return out
