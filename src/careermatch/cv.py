"""Lecture d'un CV (PDF / DOCX / texte) et extraction des compétences.

Repris de CareerMatch (cv_parser.py) ; le dictionnaire de compétences est maintenant
construit à partir du vocabulaire O*NET (technologies) + compétences transverses.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .onet import OnetCatalog
from .app_skills import strip_contact
from .text import GENERIC_TO_ONET, _aliases, norm_skill

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

COMMON_TECH = """python java javascript typescript php c c++ c# go rust ruby kotlin swift scala r matlab
sql mysql postgresql mongodb redis oracle sqlite elasticsearch cassandra
html css sass react angular vue node express django flask fastapi spring symfony laravel .net
docker kubernetes terraform ansible jenkins gitlab github git linux unix windows bash powershell
amazon web services microsoft azure google cloud platform openstack vmware
spark hadoop kafka airflow tableau power bi excel microsoft office sap salesforce jira confluence
tensorflow pytorch scikit-learn pandas numpy opencv keras machine learning deep learning
android ios flutter react native figma photoshop illustrator autocad solidworks
vhdl verilog fpga labview simulink embedded systems arduino raspberry pi
selenium cypress junit pytest postman graphql rest api soap microservices
scrum agile kanban devops ci/cd""".split()


@lru_cache(maxsize=1)
def _lexicon(n_items: int, items: tuple[str, ...]) -> list[str]:
    lex = set(GENERIC_TO_ONET) | set(_aliases()) | set(_aliases().values())
    multi = ["amazon web services", "microsoft azure", "google cloud platform", "power bi",
             "microsoft office", "machine learning", "deep learning", "react native",
             "embedded systems", "raspberry pi", "rest api", "project management",
             "data analysis", "problem solving", "time management", "team management",
             "google colab", "visual studio code", "vs code"]
    lex |= set(COMMON_TECH) | set(multi)
    lex |= {name for name in items if 1 <= len(name.split()) <= 2 and len(name) >= 3}
    return sorted(lex, key=len, reverse=True)


def extract_text(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Formats acceptés : PDF, DOCX ou TXT.")
    if ext == ".pdf":
        from pypdf import PdfReader
        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    elif ext == ".docx":
        from docx import Document
        d = Document(str(path))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.extend(c.text for c in row.cells if c.text.strip())
        text = "\n".join(parts)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        raise ValueError("Aucun texte détecté (le PDF est peut-être une image scannée).")
    return text


def extract_skills(text: str, cat: OnetCatalog) -> list[str]:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    found = []
    taken = low
    for term in _lexicon(cat.n_items, tuple(cat.item_names)):
        pat = r"(?<![a-z0-9+#])" + re.escape(term) + r"(?![a-z0-9+#])"
        if re.search(pat, taken):
            found.append(norm_skill(term))
            taken = re.sub(pat, " ", taken)      # évite « java » dans « java script » etc.
    return list(dict.fromkeys(found))


def parse_cv(path: str | Path, cat: OnetCatalog) -> dict:
    text = extract_text(path)
    email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return {"skills": extract_skills(strip_contact(text), cat), "email": email.group(0) if email else "",
            "n_caracteres": len(text)}
