"""Figures vectorielles (PDF) de l'article -> reports/article/figs/"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"
A = R / "article"
F = A / "figs_en"
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "legend.fontsize": 7.5, "pdf.fonttype": 42})

LAB = {"random": "Random", "popularity": "Popularity", "cb_tfidf": "CB TF-IDF", "cb_competences": "CB skills",
       "cf_itemknn": "CF item-kNN", "cf_als": "CF ALS", "dl_two_tower": "DL two-tower",
       "hybrid_weighted": "Hybrid", "ml_lambdamart": "ML LambdaMART", "gnn_lightgcn": "GNN LightGCN"}
COL = {"random": "#9aa0a6", "popularity": "#5f6368", "cb_tfidf": "#1f5fa8", "cb_competences": "#7fa7d6",
       "cf_itemknn": "#2e8b3a", "cf_als": "#8cc98f", "dl_two_tower": "#9b4f96",
       "hybrid_weighted": "#e8730c", "ml_lambdamart": "#d62728", "gnn_lightgcn": "#0e9aa7"}
ORDER = list(LAB)

# 1. HR@k (E1)
h = pd.read_csv(A / "hr_at_k.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, sc, title in zip(axes, ["E1_metier_declare", "E2_candidatures"], ["E1 — declared occupation", "E2 — applications"]):
    d = h[h.scenario == sc]
    for m in ORDER:
        x = d[d.modele == m]
        ax.plot(x.k, x.HR, color=COL[m], lw=2.0 if m in ("cb_tfidf", "hybrid_weighted", "ml_lambdamart", "gnn_lightgcn") else 1.2,
                ls="--" if m in ("random", "popularity") else "-", label=LAB[m])
    ax.set_title(title); ax.set_xlabel("k"); ax.set_xticks([1, 5, 10, 15, 20]); ax.grid(alpha=.25)
axes[0].set_ylabel("Hit Rate@k")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, ncol=5, loc="lower center", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, .14, 1, 1)); fig.savefig(F / "hr_at_k.pdf"); plt.close(fig)

# 2. Écart de domaine : validation O*NET vs JTH
v = pd.read_csv(R / "validation_onet.csv").set_index("modele")
j = pd.read_csv(R / "resultats_jth.csv")
j = j[j.scenario == "E1_metier_declare"].set_index("modele")
fig, ax = plt.subplots(figsize=(3.4, 3.0))
off = {"cb_tfidf": (-52, 2), "hybrid_weighted": (6, 3), "ml_lambdamart": (6, -5), "dl_two_tower": (6, -9),
       "cf_itemknn": (-58, -3), "cf_als": (6, -4), "popularity": (5, 4), "cb_competences": (6, -4), "random": (6, 2),
       "gnn_lightgcn": (-62, 3)}
for m in ORDER:
    ax.scatter(v.loc[m, "NDCG@10"], j.loc[m, "NDCG@10"], s=36, color=COL[m], zorder=3, edgecolor="white", lw=.6)
    ax.annotate(LAB[m], (v.loc[m, "NDCG@10"], j.loc[m, "NDCG@10"]), xytext=off[m], textcoords="offset points", fontsize=7)
ax.plot([0, .7], [0, .7], ls=":", color="#999", lw=1)
ax.text(.47, .52, "y = x", color="#888", fontsize=7, rotation=38)
ax.set_xlim(-.02, .7); ax.set_ylim(-.02, .56)
ax.set_xlabel("NDCG@10 — O*NET validation (pseudo-candidates)"); ax.set_ylabel("NDCG@10 — JTH E1 (real candidates)")
ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "ecart_domaine.pdf"); plt.close(fig)

# 3. Choix de gamma
g = pd.read_csv(A / "gamma_onet.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.plot(g.gamma, g.tfidf, "o-", color=COL["cb_tfidf"], label="CB TF-IDF")
ax.plot(g.gamma, g.itemknn, "s-", color=COL["cf_itemknn"], label="CF item-kNN")
ax.axvline(.5, color=COL["cb_tfidf"], ls=":", lw=1); ax.axvline(.9, color=COL["cf_itemknn"], ls=":", lw=1)
ax.set_xlabel(r"length exponent $\gamma$ (1 = standard cosine)"); ax.set_ylabel("NDCG@10 (O*NET validation)")
ax.invert_xaxis(); ax.legend(frameon=False); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "gamma.pdf"); plt.close(fig)

# 4. Richesse du profil
r = pd.read_csv(A / "richesse_profil.csv")
r = r[r.scenario == "E1_metier_declare"]
cls = ["0-3", "4-7", "8-12", "13+"]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for m in ["popularity", "cb_tfidf", "cf_itemknn", "dl_two_tower", "hybrid_weighted", "ml_lambdamart", "gnn_lightgcn"]:
    x = r[r.modele == m].set_index("classe").loc[cls]
    ax.plot(range(4), x["NDCG@10"], marker="o", color=COL[m], label=LAB[m], ls="--" if m == "popularity" else "-", ms=3.5)
n = r[r.modele == "random"].set_index("classe").loc[cls, "n"]
ax.set_xticks(range(4)); ax.set_xticklabels([f"{c}\n(n={v:,})".replace(",", ",") for c, v in zip(cls, n)], fontsize=7)
ax.set_xlabel("recognized technologies in the profile"); ax.set_ylabel("NDCG@10 (E1)")
ax.legend(frameon=False, fontsize=6.5, ncol=2); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(F / "richesse.pdf"); plt.close(fig)

# 5. Par métier cible
p = pd.read_csv(A / "par_metier_E1.csv")
top = p[p.modele == "cb_tfidf"].sort_values("n", ascending=False).head(8)["cible"].tolist()
fig, ax = plt.subplots(figsize=(3.4, 3.1))
w = .21
for i, m in enumerate(["popularity", "cb_tfidf", "hybrid_weighted", "gnn_lightgcn"]):
    x = p[p.modele == m].set_index("cible").loc[top]
    ax.barh([k + (i - 1.5) * w for k in range(len(top))], x.HR10, height=w, color=COL[m], label=LAB[m])
nn = p[p.modele == "cb_tfidf"].set_index("cible").loc[top, "n"]
short = {"Computer and Information Systems Managers": "CIS Managers",
         "Information Technology Project Managers": "IT Project Managers",
         "Computer Systems Engineers/Architects": "Systems Engineers/Archit.",
         "Software Quality Assurance Analysts and Testers": "QA Analysts & Testers",
         "Project Management Specialists": "Project Mgmt Specialists",
         "Database Administrators": "Database Administrators",
         "Network and Computer Systems Administrators": "Network & Sys. Admins"}
ax.set_yticks(range(len(top))); ax.set_yticklabels([f"{short.get(t, t)} ({v:,})".replace(",", ",") for t, v in zip(top, nn)], fontsize=6.8)
ax.invert_yaxis(); ax.set_xlabel("HR@10 (E1)"); ax.set_xlim(0, 1.05)
ax.grid(alpha=.25, axis="x")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.8, loc="upper center", ncol=4)
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(F / "par_metier.pdf"); plt.close(fig)

# 6. Ablation
ab = {"v1": ("reports/resultats_jth_v1_avant_normalisation.csv"), "v2": "reports/v2/resultats_jth.csv",
      "v3": "reports/v3/resultats_jth.csv", "v4": "reports/v4/resultats_jth.csv"}
rows = []
for k, f in ab.items():
    d = pd.read_csv(R.parent / f)
    d = d[d.scenario == "E1_metier_declare"].set_index("modele")
    for m in ["cb_tfidf", "dl_two_tower", "hybrid_weighted", "ml_lambdamart"]:
        rows.append({"v": k, "m": m, "ndcg": d.loc[m, "NDCG@10"]})
ab = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for m in ["cb_tfidf", "hybrid_weighted", "ml_lambdamart", "dl_two_tower"]:
    x = ab[ab.m == m]
    ax.plot(x.v, x.ndcg, "o-", color=COL[m], label=LAB[m], ms=4)
ax.set_xticks(range(4)); ax.set_xticklabels(["v1\ncosine", "v2\n+ pivoted norm.", "v3\n+ random. pseudo\n+ LTR/TF-IDF", "v4\n(final)"], fontsize=6.8)
ax.set_ylabel("NDCG@10 (E1)"); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left"); ax.grid(alpha=.25)
ax.set_ylim(.25, .53)
fig.tight_layout(); fig.savefig(F / "ablation.pdf"); plt.close(fig)

# 7. NDCG@10 par modèle et scénario
fig, ax = plt.subplots(figsize=(7.0, 2.4))
d = j.loc[ORDER]
e2 = pd.read_csv(R / "resultats_jth.csv"); e2 = e2[e2.scenario == "E2_candidatures"].set_index("modele").loc[ORDER]
x = range(len(ORDER))
ax.bar([i - .2 for i in x], d["NDCG@10"], .4, color=[COL[m] for m in ORDER], label="E1 — declared occupation")
ax.bar([i + .2 for i in x], e2["NDCG@10"], .4, color=[COL[m] for m in ORDER], alpha=.45, hatch="///", edgecolor="white", label="E2 — applications")
for i, (a, b) in enumerate(zip(d["NDCG@10"], e2["NDCG@10"])):
    ax.text(i - .2, a + .01, f"{a:.2f}", ha="center", fontsize=6.5)
    ax.text(i + .2, b + .01, f"{b:.2f}", ha="center", fontsize=6.5, color="#444")
ax.set_xticks(list(x)); ax.set_xticklabels([LAB[m] for m in ORDER], fontsize=7.5, rotation=18, ha="right")
ax.set_ylabel("NDCG@10"); ax.legend(frameon=False, loc="upper left"); ax.set_ylim(0, .58)
fig.tight_layout(); fig.savefig(F / "ndcg_modeles.pdf"); plt.close(fig)
print(sorted(p.name for p in F.glob("*.pdf")))
