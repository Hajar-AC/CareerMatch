"""Normalisation des compétences et correspondance vers le vocabulaire O*NET."""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from .config import SKILL_ALIASES

# Mots trop génériques pour identifier une technologie
STOP_TOKENS = {
    "software", "the", "and", "of", "for", "a", "an", "tool", "tools", "to", "in",
    "on", "with", "language", "programming", "framework", "platform", "suite",
}

# Les 35 compétences O*NET (mêmes noms que dans onet_occupation_skills_detailed)
ONET_SKILLS_35 = [
    "Active Learning", "Active Listening", "Complex Problem Solving", "Coordination",
    "Critical Thinking", "Equipment Maintenance", "Equipment Selection", "Installation",
    "Instructing", "Judgment and Decision Making", "Learning Strategies",
    "Management of Financial Resources", "Management of Material Resources",
    "Management of Personnel Resources", "Mathematics", "Monitoring", "Negotiation",
    "Operation and Control", "Operations Analysis", "Operations Monitoring", "Persuasion",
    "Programming", "Quality Control Analysis", "Reading Comprehension", "Repairing",
    "Science", "Service Orientation", "Social Perceptiveness", "Speaking",
    "Systems Analysis", "Systems Evaluation", "Technology Design", "Time Management",
    "Troubleshooting", "Writing",
]

# Compétences transverses (soft skills JTH) -> compétences O*NET.
# Dictionnaire écrit à la main à partir des définitions O*NET (aucune donnée JTH utilisée).
GENERIC_TO_ONET = {
    "communication": ["Speaking", "Writing", "Active Listening"],
    "oral communication": ["Speaking"], "written communication": ["Writing"],
    "presentation": ["Speaking"], "public speaking": ["Speaking"], "writing": ["Writing"],
    "technical writing": ["Writing"], "documentation": ["Writing"], "listening": ["Active Listening"],
    "active listening": ["Active Listening"],
    "teamwork": ["Coordination", "Social Perceptiveness"], "team work": ["Coordination", "Social Perceptiveness"],
    "team player": ["Coordination", "Social Perceptiveness"], "team spirit": ["Coordination", "Social Perceptiveness"],
    "collaboration": ["Coordination", "Social Perceptiveness"], "cooperation": ["Coordination"],
    "interpersonal skills": ["Social Perceptiveness"], "empathy": ["Social Perceptiveness"],
    "emotional intelligence": ["Social Perceptiveness"],
    "problem solving": ["Complex Problem Solving"], "problem-solving": ["Complex Problem Solving"],
    "analytical skills": ["Critical Thinking", "Systems Analysis"], "analytical thinking": ["Critical Thinking"],
    "analysis": ["Critical Thinking", "Systems Analysis"], "critical thinking": ["Critical Thinking"],
    "rigor": ["Quality Control Analysis", "Monitoring"], "rigour": ["Quality Control Analysis", "Monitoring"],
    "attention to detail": ["Quality Control Analysis", "Monitoring"], "autonomy": ["Time Management", "Active Learning"],
    "decision making": ["Judgment and Decision Making"], "decision-making": ["Judgment and Decision Making"],
    "leadership": ["Management of Personnel Resources", "Coordination"],
    "team management": ["Management of Personnel Resources", "Coordination"],
    "management": ["Management of Personnel Resources"], "people management": ["Management of Personnel Resources"],
    "mentoring": ["Instructing"], "coaching": ["Instructing"], "training": ["Instructing"], "teaching": ["Instructing"],
    "project management": ["Coordination", "Time Management", "Management of Material Resources"],
    "time management": ["Time Management"], "organization": ["Time Management", "Coordination"],
    "organisation": ["Time Management", "Coordination"], "planning": ["Time Management", "Coordination"],
    "budget management": ["Management of Financial Resources"], "budgeting": ["Management of Financial Resources"],
    "negotiation": ["Negotiation"], "persuasion": ["Persuasion"], "sales": ["Persuasion", "Negotiation"],
    "customer service": ["Service Orientation"], "customer relationship": ["Service Orientation"],
    "customer focus": ["Service Orientation"], "client relationship": ["Service Orientation"],
    "adaptability": ["Active Learning"], "flexibility": ["Active Learning"], "curiosity": ["Active Learning"],
    "continuous learning": ["Active Learning", "Learning Strategies"], "learning": ["Learning Strategies"],
    "creativity": ["Technology Design"], "innovation": ["Technology Design"], "design": ["Technology Design"],
    "troubleshooting": ["Troubleshooting"], "debugging": ["Troubleshooting", "Programming"],
    "testing": ["Quality Control Analysis"], "quality assurance": ["Quality Control Analysis"],
    "monitoring": ["Monitoring", "Operations Monitoring"], "maintenance": ["Equipment Maintenance", "Repairing"],
    "mathematics": ["Mathematics"], "statistics": ["Mathematics", "Science"], "research": ["Science"],
    "data analysis": ["Systems Analysis", "Mathematics"], "system analysis": ["Systems Analysis"],
    "systems analysis": ["Systems Analysis"], "software development": ["Programming", "Technology Design"],
    "programming": ["Programming"], "coding": ["Programming"], "algorithms": ["Programming", "Mathematics"],
    "machine learning": ["Programming", "Mathematics", "Science"],
    "electronics": ["Science", "Technology Design"], "installation": ["Installation"],
    "stress management": ["Monitoring"], "resilience": ["Monitoring"], "proactivity": ["Active Learning"],
}

_ALIASES: dict[str, str] | None = None


def _aliases() -> dict[str, str]:
    global _ALIASES
    if _ALIASES is None:
        try:
            df = pd.read_csv(SKILL_ALIASES, encoding="utf-8-sig")
            _ALIASES = {str(a).strip().lower(): str(b).strip().lower()
                        for a, b in zip(df["variant"], df["canonical"])}
        except Exception:
            _ALIASES = {}
        _ALIASES.update({"gcp": "google cloud platform",
                         "k8s": "kubernetes", "js": "javascript", "ts": "typescript",
                         "ms office": "microsoft office", "postgres": "postgresql",
                         "golang": "go", "ml": "machine learning"})
    return _ALIASES


def _strip_js(tok: str) -> str:
    # react.js / reactjs / vue.js -> react / vue (même règle des deux côtés)
    if tok in {"js", "json", "jsp", "jss"}:
        return tok
    if tok.endswith(".js") and len(tok) > 3:
        return tok[:-3]
    if tok.endswith("js") and len(tok) > 4 and tok[-3] != ".":
        return tok[:-2]
    return tok


@lru_cache(maxsize=200_000)
def norm_skill(s: str) -> str:
    """Forme canonique d'une compétence (minuscules, alias, ponctuation)."""
    s = str(s).strip().lower()
    s = _aliases().get(s, s)
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z0-9+#./ -]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _aliases().get(s, s)
    toks = [_strip_js(t.strip(".")) if t not in {".net"} else t for t in s.split(" ")]
    return " ".join(t for t in toks if t)


def tokens(s: str) -> frozenset[str]:
    return frozenset(t for t in re.split(r"[ /-]", norm_skill(s)) if t and t not in STOP_TOKENS)


def split_skills(value) -> list[str]:
    """'python;react.js;html/css' -> ['python', 'react', 'html', 'css']"""
    if value is None or (isinstance(value, float) and value != value):
        return []
    out = []
    for part in str(value).split(";"):
        part = part.strip()
        if not part or part.startswith("_rare"):
            continue
        subparts = part.split("/") if "/" in part and len(part) < 30 else [part]
        for p in subparts:
            n = norm_skill(p)
            if n:
                out.append(n)
    return out


def generic_to_onet(skill: str) -> list[str]:
    s = norm_skill(skill)
    if s in GENERIC_TO_ONET:
        return GENERIC_TO_ONET[s]
    s2 = s.replace("-", " ")
    if s2 in GENERIC_TO_ONET:
        return GENERIC_TO_ONET[s2]
    for name in ONET_SKILLS_35:
        if s == name.lower():
            return [name]
    return []
