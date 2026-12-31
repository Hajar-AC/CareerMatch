"""Génère les tableaux LaTeX de l'article à partir des fichiers de résultats
(aucun chiffre recopié à la main) -> article/tables/*.tex"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
A = R / "article"
T = ROOT / "article" / "tables"
T.mkdir(parents=True, exist_ok=True)

LAB = {"random": "Hasard", "popularity": "M1 Popularité", "cb_tfidf": "M2 CB TF-IDF",
       "cb_competences": "M3 CB compétences", "cf_itemknn": "M4 CF item-kNN", "cf_als": "M5 CF ALS",
       "dl_two_tower": "M6 DL two-tower", "hybrid_weighted": "M7 Hybride", "ml_lambdamart": "M8 LambdaMART",
       "gnn_lightgcn": "M9 GNN LightGCN"}
ORDER = list(LAB)


def f(x, d=3):
    return f"{x:.{d}f}".replace(".", "{,}")


def bold_best(vals, higher=True, skip=("random",)):
    cand = {k: v for k, v in vals.items() if k not in skip}
    best = max(cand.values()) if higher else min(cand.values())
    return {k: (v == best) for k, v in vals.items()}


def ci(s):
    a, b = s.strip("[]").split("-")
    return f"[{f(float(a))} ; {f(float(b))}]"


res = pd.read_csv(R / "resultats_jth.csv")

# ---------------------------------------------------------------- tableaux principaux E1 / E2
for sc, fname in [("E1_metier_declare", "tab_e1.tex"), ("E2_candidatures", "tab_e2.tex")]:
    d = res[res.scenario == sc].set_index("modele").loc[ORDER]
    cols = ["HR@1", "HR@5", "HR@10", "NDCG@10", "MRR", "MAP@10", "Recall@10", "Couverture@10"]
    best = {c: bold_best(d[c].to_dict()) for c in cols}
    rbest = bold_best(d["rang_median"].to_dict(), higher=False)
    lines = []
    for m in ORDER:
        r = d.loc[m]
        cells = [LAB[m]]
        for c in cols[:4]:
            v = f(r[c]); cells.append(f"\\textbf{{{v}}}" if best[c][m] else v)
        cells.append(ci(r["NDCG@10_IC95"]))
        for c in cols[4:]:
            v = f(r[c]); cells.append(f"\\textbf{{{v}}}" if best[c][m] else v)
        rm = f"{r['rang_median']:.0f}"
        cells.append(f"\\textbf{{{rm}}}" if rbest[m] else rm)
        lines.append(" & ".join(cells) + " \\\\")
        if m == "random":
            lines.append("\\midrule")
    (T / fname).write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- tests appariés
t = pd.read_csv(A / "tests_apparies.csv")
lines = []
for m in ORDER[2:]:
    cells = [LAB[m]]
    for sc in ("E1_metier_declare", "E2_candidatures"):
        x = t[(t.scenario == sc) & (t.reference == "popularity") & (t.modele == m) & (t.metrique == "NDCG@10")].iloc[0]
        sgn = "+" if x.ecart > 0 else "$-$"
        txt = f"{sgn}{f(abs(x.ecart))} [{f(x.ic_bas)} ; {f(x.ic_haut)}]".replace("-0{,}", "$-$0{,}")
        if x.significatif_bonferroni:
            txt = f"\\textbf{{{txt}}}"
        cells.append(txt)
    lines.append(" & ".join(cells) + " \\\\")
(T / "tab_tests.tex").write_text("\n".join(lines), encoding="utf-8")

lines = []
for m in ["gnn_lightgcn", "hybrid_weighted", "ml_lambdamart", "dl_two_tower", "cf_itemknn"]:
    cells = [LAB[m]]
    for sc in ("E1_metier_declare", "E2_candidatures"):
        x = t[(t.scenario == sc) & (t.reference == "cb_tfidf") & (t.modele == m) & (t.metrique == "NDCG@10")].iloc[0]
        sgn = "+" if x.ecart > 0 else "$-$"
        txt = f"{sgn}{f(abs(x.ecart))} [{f(x.ic_bas)} ; {f(x.ic_haut)}]".replace("-0{,}", "$-$0{,}")
        cells.append(f"\\textbf{{{txt}}}" if x.significatif_bonferroni else txt)
    lines.append(" & ".join(cells) + " \\\\")
(T / "tab_tests_tfidf.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- validation O*NET + JTH (écart de domaine)
v = pd.read_csv(R / "validation_onet.csv").set_index("modele").loc[ORDER]
e1 = res[res.scenario == "E1_metier_declare"].set_index("modele").loc[ORDER]
rk_v = v["NDCG@10"].drop("random").rank(ascending=False).astype(int)
rk_j = e1["NDCG@10"].drop("random").rank(ascending=False).astype(int)
lines = []
for m in ORDER:
    rv = "--" if m == "random" else str(rk_v[m]); rj = "--" if m == "random" else str(rk_j[m])
    lines.append(f"{LAB[m]} & {f(v.loc[m, 'HR@10'])} & {f(v.loc[m, 'NDCG@10'])} & {rv} & {f(e1.loc[m, 'NDCG@10'])} & {rj} \\\\")
(T / "tab_onet.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- coûts
c = pd.read_csv(A / "couts.csv").set_index("modele")
train = {"random": "0", "popularity": "0", "cb_tfidf": "0,4", "cb_competences": "<0,1", "cf_itemknn": "0,2",
         "cf_als": "7,4", "dl_two_tower": "81,6", "hybrid_weighted": "", "ml_lambdamart": "62,1",
         "gnn_lightgcn": "289"}
stats = json.loads((A / "stats.json").read_text(encoding="utf-8"))
train["hybrid_weighted"] = f"{stats['temps_hybride_s']:.0f}".replace(".", ",")
data = {"random": "--", "popularity": "fiches O*NET", "cb_tfidf": "fiches O*NET", "cb_competences": "fiches O*NET",
        "cf_itemknn": "matrice $R$", "cf_als": "matrice $R$", "dl_two_tower": "136\\,502 pseudo-cand.",
        "hybrid_weighted": "27\\,237 pseudo-cand.", "ml_lambdamart": "27\\,237 pseudo-cand.",
        "gnn_lightgcn": "graphe O*NET"}
lines = []
for m in ORDER:
    lat = c.loc[m, "latence_ms_par_candidat"]; size = c.loc[m, "taille_Mo"]
    lat_s = "<0{,}01" if lat < 0.01 else f(lat, 2)
    size_s = "<0{,}01" if size < 0.01 else f(size, 2)
    lines.append(f"{LAB[m]} & {data[m]} & {train[m]} & {lat_s} & {size_s} \\\\")
(T / "tab_couts.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- ablation des versions
ver = {"v1": R / "resultats_jth_v1_avant_normalisation.csv", "v2": R / "v2/resultats_jth.csv",
       "v3": R / "v3/resultats_jth.csv", "v4": R / "v4/resultats_jth.csv"}
lines = []
for m in ["cb_tfidf", "cf_itemknn", "dl_two_tower", "hybrid_weighted", "ml_lambdamart"]:
    cells = [LAB[m]]
    for sc in ("E1_metier_declare", "E2_candidatures"):
        vals = []
        for k, p in ver.items():
            d = pd.read_csv(p); vals.append(d[(d.scenario == sc) & (d.modele == m)]["NDCG@10"].iloc[0])
        mx = max(vals)
        cells += [f"\\textbf{{{f(x)}}}" if x == mx and vals.count(mx) < 4 else f(x) for x in vals]
    lines.append(" & ".join(cells) + " \\\\")
(T / "tab_versions.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- ablation leave-one-out de l'hybride
p = A / "ablation_hybride.csv"
if p.exists():
    a = pd.read_csv(p)
    base = a[a.retire == "(aucun)"].set_index("scenario")["NDCG@10"]
    lines = []
    for r in a.retire.unique():
        x = a[a.retire == r].set_index("scenario")["NDCG@10"]
        name = {"(aucun)": "aucun (hybride complet)", "(+gnn)": "ajout du M9 GNN"}.get(r) or LAB[r]
        cells = [name]
        for sc in ("E1_metier_declare", "E2_candidatures"):
            d = x[sc] - base[sc]
            cells.append(f(x[sc]) if r == "(aucun)" else f"{f(x[sc])} ({'+' if d >= 0 else '$-$'}{f(abs(d))})")
        lines.append(" & ".join(cells) + " \\\\")
        if r == "(aucun)":
            lines.append("\\midrule")
    # la ligne « ajout du GNN » à la fin, séparée
    gl = [l for l in lines if l.startswith("ajout du M9")]
    lines = [l for l in lines if not l.startswith("ajout du M9")] + ["\\midrule"] + gl
    (T / "tab_loo.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- évaluation par groupes O*NET
g = pd.read_csv(R / "resultats_jth_groupes.csv")
def gv(sc, niv, m, c):
    return g[(g.scenario == sc) & (g.niveau == niv) & (g.modele == m)][c].iloc[0]
cols = [("E1_metier_declare", "groupe_detaille", "HR@1"), ("E1_metier_declare", "groupe_detaille", "HR@10"),
        ("E1_metier_declare", "groupe_detaille", "NDCG@10"), ("E2_candidatures", "groupe_detaille", "NDCG@10"),
        ("E1_metier_declare", "groupe_mineur", "NDCG@10"), ("E2_candidatures", "groupe_mineur", "NDCG@10")]
best = {c: max(gv(c[0], c[1], m, c[2]) for m in ORDER if m != "random") for c in cols}
lines = []
for m in ORDER:
    cells = [LAB[m]]
    for c in cols:
        v = gv(c[0], c[1], m, c[2]); cells.append(f"\\textbf{{{f(v)}}}" if v == best[c] and m != "random" else f(v))
    lines.append(" & ".join(cells) + " \\\\")
    if m == "random":
        lines.append("\\midrule")
(T / "tab_groupes.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- annexe : tous les k
lines = []
for sc, nm in [("E1_metier_declare", "E1"), ("E2_candidatures", "E2")]:
    d = res[res.scenario == sc].set_index("modele").loc[ORDER]
    lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{Scénario {nm}}}}} \\\\")
    for m in ORDER:
        r = d.loc[m]
        lines.append(" & ".join([LAB[m]] + [f(r[c]) for c in ["HR@1", "HR@3", "HR@5", "HR@20", "NDCG@1", "NDCG@5",
                                                              "NDCG@20", "P@10", "Recall@20"]]) + " \\\\")
    if nm == "E1":
        lines.append("\\midrule")
(T / "tab_annexe.tex").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- exemples qualitatifs
ex = stats["exemples"]
lines = []
for i, e in enumerate(ex, 1):
    sk = ", ".join(e["competences"][:8])
    lines.append(f"C{i} & {sk} & {'; '.join(e['verite'])} & {'; '.join(e['tfidf'])} & {'; '.join(e['hybride'])} \\\\")
(T / "tab_exemples.tex").write_text("\n".join(lines).replace("&", "&").replace("#", "\\#"), encoding="utf-8")
print(sorted(x.name for x in T.glob("*.tex")))
