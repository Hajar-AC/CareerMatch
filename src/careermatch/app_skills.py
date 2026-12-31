"""Nettoyage des compétences saisies dans l'APPLICATION uniquement.

Ce module n'est utilisé ni par l'entraînement ni par l'évaluation : les profils JTH
sont construits sans lui, donc tous les résultats rapportés restent inchangés.

Il corrige deux défauts visibles quand on teste un vrai CV :
1. des frameworks absents d'O*NET (Laravel, FastAPI, Next.js…) sont reliés à la
   technologie O*NET sur laquelle ils reposent (PHP, Python, Node.js / React…) ;
2. des mots courts qui touchaient de mauvais logiciels (« express », « next »,
   « agile ») ne sont plus rapprochés de ces logiciels.
"""
from __future__ import annotations

import re

from .text import norm_skill

# compétence saisie (normalisée) -> technologies O*NET équivalentes (noms exacts O*NET)
APP_EQUIVALENTS: dict[str, list[str]] = {
    "laravel": ["php"],
    "symfony": ["php"],
    "codeigniter": ["php"],
    "fastapi": ["python"],
    "fast api": ["python"],
    "express": ["node"],          # Express.js (normalisé en « express »)
    "expressjs": ["node"],
    "next": ["react", "node"],    # Next.js (normalisé en « next »)
    "nextjs": ["react", "node"],
    "nuxt": ["vue"],
    "nuxtjs": ["vue"],
    "vscode": ["microsoft visual studio"],
    "vs code": ["microsoft visual studio"],
    "visual studio code": ["microsoft visual studio"],
    "oracle": ["oracle database"],
    "google colab": ["jupyter notebook"],
    "colab": ["jupyter notebook"],
    "api": ["restful api"],
    "rest api": ["restful api"],
}

# Méthodes de travail : pas de technologie O*NET correspondante (évite « Agile PLM »)
APP_METHODS = {"agile", "scrum", "kanban"}


def prepare_skills(skills: list[str]) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Renvoie (compétences à donner au modèle, équivalences appliquées, méthodes écartées)."""
    out: list[str] = []
    equiv: dict[str, list[str]] = {}
    methods: list[str] = []
    for s in skills:
        k = norm_skill(s)
        if not k:
            continue
        if k in APP_METHODS:
            methods.append(k)
        elif k in APP_EQUIVALENTS:
            equiv[k] = APP_EQUIVALENTS[k]
            out.extend(APP_EQUIVALENTS[k])
        else:
            out.append(s)
    return list(dict.fromkeys(out)), equiv, list(dict.fromkeys(methods))


# Fragments de la ligne de contact d'un CV : « LinkedIn: linkedin.com/in/… », URL, e-mail
_CONTACT = [
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",                        # e-mail
    r"\b(?:linkedin|github|gitlab|portfolio|website|site web|e-?mail|phone|t[ée]l[ée]phone|tel)\s*:\s*\S+",
    r"(?:https?://|www\.)\S+",                                                   # URL
    r"\b[\w.-]+\.(?:com|io|org|net|dev|me|ma|fr)(?:/\S*)?",                       # domaine nu
    r"\+?\d[\d\s().-]{7,}\d",                                                     # téléphone
]


def strip_contact(text: str) -> str:
    """Retire e-mails, URL, numéros et libellés de contact avant d'extraire les compétences."""
    for pat in _CONTACT:
        text = re.sub(pat, " ", text, flags=re.IGNORECASE)
    return text
