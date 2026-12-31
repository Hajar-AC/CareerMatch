"""Évalue sur JTH tous les modèles entraînés sur O*NET.

    python scripts/evaluate.py            # tous les candidats
    python scripts/evaluate.py --max 3000 # échantillon rapide

Sorties dans reports/ : resultats_jth.csv, resultats_jth.md, par_metier_*.csv,
exemples_recommandations.json et figures/*.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from careermatch import config
from careermatch.jth import load_jth_eval
from careermatch.metrics import per_query, summarize, to_groups, topk
from careermatch.models.base import zscore
from careermatch.onet import OnetCatalog

ORDER = ["random", "popularity", "cb_tfidf", "cb_competences", "cf_itemknn", "cf_als",
         "dl_two_tower", "hybrid_weighted", "ml_lambdamart", "gnn_lightgcn"]
BASE = ORDER[:7]
SHOW = ["HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR", "MAP@10", "Recall@10",
        "rang_median", "Couverture@10"]


def score_all(models, profiles, chunk=4000):
    """Scores de tous les modèles, par paquets ; réutilise les scores de base pour hybride/LTR."""
    hyb, ltr = models["hybrid_weighted"], models["ml_lambdamart"]
    out = {k: [] for k in ORDER}
    for s in range(0, len(profiles), chunk):
        P = profiles[s:s + chunk]
        raw = {k: models[k].score(P) for k in BASE}
        raw["gnn_lightgcn"] = models["gnn_lightgcn"].score(P)
        Z = [zscore(raw[c.name]) for c in hyb.components]
        raw["hybrid_weighted"] = hyb.combine(Z)
        raw["ml_lambdamart"] = ltr.score(P, Z=Z)
        for k in ORDER:
            out[k].append(raw[k])
        print(f"   {min(s + chunk, len(profiles))}/{len(profiles)}", flush=True)
    return out


def main(max_candidates=None):
    t0 = time.time()
    rep = config.REPORTS; (rep / "figures").mkdir(parents=True, exist_ok=True)
    cat = OnetCatalog()
    models = joblib.load(config.ARTIFACTS / "models.joblib")["models"]
    sets = load_jth_eval(cat, max_candidates)
    rows, examples, grows = [], {}, []
    for name, es in sets.items():
        print(f"\n== {name} : {len(es.profiles)} candidats JTH")
        chunks = score_all(models, es.profiles)
        for m in ORDER:
            pqs = []
            tops = []
            off = 0
            for S in chunks[m]:
                pqs.append(per_query(S, es.relevance[off:off + len(S)]))
                tops.append(topk(S, 10))
                off += len(S)
            pq = pd.concat(pqs, ignore_index=True)
            top10 = np.concatenate(tops)
            # évaluation au niveau des groupes O*NET (détaillé : 15-125x ; mineur : 15-12xx)
            for gname, garr in (("groupe_detaille", cat.broad_group),
                                ("groupe_mineur", np.array([c[:5] for c in cat.codes]))):
                gq, off = [], 0
                for S in chunks[m]:
                    G, rg, ng = to_groups(S, es.relevance[off:off + len(S)], garr)
                    gq.append(per_query(G, rg, ks=(1, 5, 10)))
                    off += len(S)
                gq = pd.concat(gq, ignore_index=True)
                grows.append({"scenario": name, "niveau": gname, "n_groupes": ng, "modele": m,
                              **{k: float(gq[k].mean()) for k in ["HR@1", "HR@5", "HR@10", "NDCG@10", "MRR"]}})
            s = summarize(pq, top10=top10, n_items=cat.n, n_boot=300)
            rows.append({"scenario": name, "modele": m, "famille": models[m].family,
                         "n_candidats": len(pq), **s})
            if m in ("ml_lambdamart", "hybrid_weighted", "popularity"):
                # analyse par métier cible
                tgt = [cat.titles[max(r, key=r.get)] for r in es.relevance]
                pm = pd.DataFrame({"metier_cible": tgt, "HR@10": pq["HR@10"], "MRR": pq["MRR"]})
                pm = pm.groupby("metier_cible").agg(n=("HR@10", "size"), HR10=("HR@10", "mean"),
                                                    MRR=("MRR", "mean")).sort_values("n", ascending=False)
                pm.round(3).to_csv(rep / f"par_metier_{name}_{m}.csv")
            if m == "ml_lambdamart" and name.startswith("E1"):
                ex = []
                for q in range(0, min(len(es.profiles), 2000), 400):
                    ex.append({"candidat": es.profiles[q].pid,
                               "competences": es.profiles[q].skills[:15],
                               "metier_reel": [cat.titles[i] for i in es.relevance[q]],
                               "top5": [cat.titles[i] for i in top10[q][:5]]})
                examples[name] = ex

    df = pd.DataFrame(rows)
    df.to_csv(rep / "resultats_jth.csv", index=False)
    pd.DataFrame(grows).to_csv(rep / "resultats_jth_groupes.csv", index=False)
    (rep / "exemples_recommandations.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))

    md = ["# Résultats sur JTH (modèles entraînés uniquement sur O*NET)\n"]
    for name in sets:
        d = df[df.scenario == name].set_index("modele").loc[ORDER]
        md.append(f"\n## {name} — {int(d.n_candidats.iloc[0])} candidats\n")
        t = d[["famille"] + SHOW + ["NDCG@10_IC95", "MRR_IC95"]].copy()
        for c in SHOW:
            t[c] = t[c].map(lambda v: f"{v:.3f}" if v < 50 else f"{v:.0f}")
        md.append(t.to_markdown())
    (rep / "resultats_jth.md").write_text("\n".join(md), encoding="utf-8")
    plot(df, rep / "figures")
    print("\n".join(md))
    print(f"\nTerminé en {time.time() - t0:.0f}s")


def plot(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"random": "Hasard", "popularity": "Popularité", "cb_tfidf": "CB TF-IDF",
              "cb_competences": "CB compétences", "cf_itemknn": "CF item-kNN", "cf_als": "CF ALS",
              "dl_two_tower": "DL two-tower", "hybrid_weighted": "Hybride", "ml_lambdamart": "ML LambdaMART", "gnn_lightgcn": "GNN LightGCN"}
    colors = {"Référence": "#9aa0a6", "Popularité": "#9aa0a6", "Content-based": "#4C78A8",
              "Collaborative filtering": "#54A24B", "Deep learning": "#B279A2",
              "Hybride": "#F58518", "Machine learning (LTR)": "#E45756", "Graph neural network": "#17BECF"}
    for metric in ("NDCG@10", "MRR", "HR@10"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
        for ax, (name, d) in zip(axes, df.groupby("scenario")):
            d = d.set_index("modele").loc[ORDER]
            ax.bar([labels[m] for m in ORDER], d[metric], color=[colors[f] for f in d.famille])
            for i, v in enumerate(d[metric]):
                ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
            ax.set_title(name.replace("_", " "))
            ax.tick_params(axis="x", rotation=40, labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel(metric)
        fig.suptitle(f"{metric} sur JTH — modèles entraînés sur O*NET")
        fig.tight_layout()
        fig.savefig(out / f"{metric.replace('@', '_at_')}.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    main(mx)
