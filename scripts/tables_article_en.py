"""Version anglaise des tableaux : article/tables -> article/tables_en"""
import re
from pathlib import Path
T = Path(__file__).resolve().parents[1] / "article"
src, dst = T / "tables", T / "tables_en"
dst.mkdir(exist_ok=True)
REP = [("{,}", "."), ("Hasard", "Random"), ("M1 Popularité", "M1 Popularity"),
       ("M3 CB compétences", "M3 CB skills"), ("M7 Hybride", "M7 Hybrid"),
       ("fiches O*NET", "O*NET profiles"), ("matrice $R$", "matrix $R$"),
       ("aucun (hybride complet)", "none (full hybrid)"), ("ajout du M9 GNN", "adding M9 GNN"),
       ("graphe O*NET", "O*NET graph"), ("Scénario", "Scenario")]
for f in src.glob("tab_*.tex"):
    s = f.read_text(encoding="utf-8")
    for a, b in REP:
        s = s.replace(a, b)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    (dst / f.name).write_text(s, encoding="utf-8")
print(sorted(p.name for p in dst.glob("*.tex")))
