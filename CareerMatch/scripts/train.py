"""Entraîne TOUS les modèles sur O*NET uniquement.

    python scripts/train.py            # ~5-10 min sur CPU

Lots de pseudo-candidats O*NET (graines différentes, aucun recouvrement) :
  * train : entraînement du réseau deep learning
  * tune  : apprentissage des poids de l'hybride
  * ltr   : entraînement du LightGBM LambdaMART
  * val   : validation / arrêt précoce + tableau de validation interne O*NET
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from careermatch import config
from careermatch.metrics import per_query, summarize
from careermatch.models.baselines import PopularityRecommender, RandomRecommender
from careermatch.models.cf import ALSCF, ItemKNNCF
from careermatch.models.content import CompetencyContent, TfidfContent
from careermatch.models.deep import TwoTowerDL
from careermatch.models.gnn import LightGCN
from careermatch.models.hybrid import WeightedHybrid
from careermatch.models.ltr import LambdaMARTRanker
from careermatch.onet import OnetCatalog
from careermatch.pseudo import generate, relevance_from_labels


def main(fast: bool = False):
    t0 = time.time()
    config.ARTIFACTS.mkdir(exist_ok=True)
    config.REPORTS.mkdir(exist_ok=True)
    cat = OnetCatalog()
    print(f"O*NET : {cat.n} métiers, {cat.n_items} technologies, {cat.R.nnz} liens métier-techno")

    scale = 0.2 if fast else 1.0
    tr_p, tr_y = generate(cat, int(150 * scale), seed=0)
    tu_p, tu_y = generate(cat, int(30 * scale), seed=1)
    lt_p, lt_y = generate(cat, int(30 * scale), seed=3)
    va_p, va_y = generate(cat, int(15 * scale), seed=2)
    va_rel = relevance_from_labels(cat, va_y)
    print(f"Pseudo-candidats O*NET : train {len(tr_p)} | tune {len(tu_p)} | ltr {len(lt_p)} | val {len(va_p)}")

    models = {}
    for m in [RandomRecommender(), PopularityRecommender(), TfidfContent(), CompetencyContent(),
              ItemKNNCF(), ALSCF()]:
        t = time.time(); m.fit(cat); models[m.name] = m
        print(f"  {m.name:<16} entraîné en {time.time() - t:5.1f}s")

    t = time.time()
    dl = TwoTowerDL(epochs=3 if fast else 8)
    dl.fit(cat, tr_p, tr_y, val=(va_p, va_rel))
    models[dl.name] = dl
    print(f"  {dl.name:<16} entraîné en {time.time() - t:5.1f}s")

    comps = [models[k] for k in ["cb_tfidf", "cb_competences", "cf_itemknn", "cf_als",
                                 "dl_two_tower", "popularity"]]
    hyb = WeightedHybrid(comps)
    hyb.fit(cat, tu_p, tu_y)
    models[hyb.name] = hyb
    print("  hybride, poids appris :", hyb.weight_table())

    t = time.time()
    ltr = LambdaMARTRanker(hyb)
    ltr.fit(cat, lt_p, lt_y, val=(va_p, va_rel), train_relevance=relevance_from_labels(cat, lt_y))
    models[ltr.name] = ltr
    print(f"  {ltr.name:<16} entraîné en {time.time() - t:5.1f}s, {ltr.model.best_iteration_} arbres")

    # GNN : appris sur le graphe O*NET (prédiction de liens), sans pseudo-candidats
    t = time.time()
    gnn = LightGCN(layers=3, dim=128, lr=0.02, epochs=60 if fast else 300, scoring="dot")
    gnn.fit(cat, val=(va_p, va_y))
    models[gnn.name] = gnn
    print(f"  {gnn.name:<16} entraîné en {time.time() - t:5.1f}s")

    # Validation interne sur O*NET (pseudo-candidats jamais vus)
    rows = []
    for name, m in models.items():
        S = m.score(va_p)
        s = summarize(per_query(S, va_rel), S, n_boot=50)
        rows.append({"modele": name, "famille": m.family, **{k: s[k] for k in
                     ["HR@1", "HR@10", "NDCG@10", "MRR", "Couverture@10"]}})
    val_df = pd.DataFrame(rows)
    val_df.to_csv(config.REPORTS / "validation_onet.csv", index=False)
    print("\nValidation interne O*NET (pseudo-candidats) :")
    print(val_df.round(3).to_string(index=False))

    joblib.dump({"models": models, "catalog_codes": cat.codes}, config.ARTIFACTS / "models.joblib")
    meta = {
        "entrainement": "O*NET 31.0 uniquement (pseudo-candidats générés depuis les fiches métiers)",
        "n_metiers": cat.n, "n_technologies": cat.n_items,
        "pseudo_candidats": {"train": len(tr_p), "tune": len(tu_p), "ltr": len(lt_p), "val": len(va_p)},
        "poids_hybride": hyb.weight_table(),
        "dl_historique": dl.history,
        "ltr_importance": ltr.feature_importance(),
        "duree_s": round(time.time() - t0, 1),
    }
    (config.ARTIFACTS / "training_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"\nModèles sauvegardés dans {config.ARTIFACTS} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
