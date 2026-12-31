"""Jeu d'évaluation JTH : profils candidats + vérité terrain exprimée en métiers O*NET.

JTH n'est utilisé QUE pour l'évaluation. Deux scénarios :
  * E1 « métier déclaré »  : le métier actuel du candidat (job_category) -> code(s) O*NET.
  * E2 « candidatures »    : métiers des offres où le candidat a progressé dans le
                             recrutement (CV envoyé = 1, entretien = 2, offre = 3).
Le métier déclaré n'est jamais donné en entrée au modèle (seulement les compétences).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config
from .onet import OnetCatalog
from .profile import Profile, build_profile
from .text import split_skills


def load_role_map() -> dict[str, str]:
    r = pd.read_csv(config.ROLE_TO_ONET, encoding="utf-8-sig")
    return {str(a).strip().lower(): str(b).strip() for a, b in zip(r["role"], r["code"])}


def roles_to_codes(value, role_map: dict[str, str]) -> list[str]:
    if not isinstance(value, str):
        return []
    out = []
    for role in value.split(";"):
        code = role_map.get(role.strip().lower())
        if code and code not in out:
            out.append(code)
    return out


def candidate_skills(row) -> list[str]:
    skills = []
    for col in config.CANDIDATE_SKILL_COLUMNS:
        skills.extend(split_skills(row.get(col)))
    return skills


@dataclass
class EvalSet:
    name: str
    profiles: list[Profile]
    relevance: list[dict[int, int]]      # index métier O*NET -> grade de pertinence
    meta: pd.DataFrame


def load_jth_eval(cat: OnetCatalog, max_candidates: int | None = None) -> dict[str, EvalSet]:
    role_map = load_role_map()
    cand = pd.read_csv(config.JTH_CANDIDATES)
    jobs = pd.read_csv(config.JTH_JOBS)
    hist = pd.read_csv(config.JTH_HISTORY)

    profiles: dict[int, Profile] = {}
    for row in cand.to_dict("records"):
        p = build_profile(candidate_skills(row), cat, pid=str(row["candidate_id"]))
        if p.items or p.generic.any():          # au moins une compétence reconnue
            profiles[row["candidate_id"]] = p

    # ---- E1 : métier déclaré
    e1_p, e1_r, e1_m = [], [], []
    for row in cand.to_dict("records"):
        cid = row["candidate_id"]
        if cid not in profiles:
            continue
        codes = [c for c in roles_to_codes(row["job_category"], role_map) if c in cat.code_to_idx]
        if not codes:
            continue
        e1_p.append(profiles[cid])
        e1_r.append({cat.code_to_idx[c]: 1 for c in codes})
        e1_m.append({"candidate_id": cid, "job_category": row["job_category"],
                     "codes": ";".join(codes), "create_date": row["create_date"]})

    # ---- E2 : candidatures ayant progressé
    jobs["codes"] = jobs["job_category"].apply(lambda v: roles_to_codes(v, role_map))
    h = hist.merge(jobs[["job_id", "codes"]], on="job_id", how="left")
    h["grade"] = h["last_stage_reached"].map(config.STAGE_GRADE).fillna(0).astype(int)
    h = h[(h["grade"] > 0) & h["candidate_id"].isin(profiles.keys())]
    e2_p, e2_r, e2_m = [], [], []
    for cid, g in h.groupby("candidate_id"):
        rel: dict[int, int] = {}
        for codes, grade in zip(g["codes"], g["grade"]):
            for c in codes or []:
                if c in cat.code_to_idx:
                    k = cat.code_to_idx[c]
                    rel[k] = max(rel.get(k, 0), int(grade))
        if rel:
            e2_p.append(profiles[cid])
            e2_r.append(rel)
            e2_m.append({"candidate_id": cid, "n_applications": len(g), "max_grade": max(rel.values())})

    sets = {
        "E1_metier_declare": EvalSet("E1_metier_declare", e1_p, e1_r, pd.DataFrame(e1_m)),
        "E2_candidatures": EvalSet("E2_candidatures", e2_p, e2_r, pd.DataFrame(e2_m)),
    }
    if max_candidates:
        for s in sets.values():
            s.profiles, s.relevance = s.profiles[:max_candidates], s.relevance[:max_candidates]
            s.meta = s.meta.iloc[:max_candidates]
    return sets
