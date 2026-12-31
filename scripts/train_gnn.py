"""Entraîne le GNN (LightGCN) sur le graphe O*NET et l'ajoute aux modèles déjà entraînés.

    python scripts/train_gnn.py

Configuration choisie sur la validation O*NET (reports/article/gnn_grille_onet.csv) :
3 couches, dimension 128, pas 0,02, 300 époques avec arrêt précoce sur la validation O*NET.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from careermatch import config
from careermatch.metrics import per_query, summarize
from careermatch.models.gnn import LightGCN
from careermatch.onet import OnetCatalog
from careermatch.pseudo import generate, relevance_from_labels

cat = OnetCatalog()
bundle = joblib.load(config.ARTIFACTS / "models.joblib")
va_p, va_y = generate(cat, 15, seed=2)            # même lot de validation que train.py
t = time.time()
gnn = LightGCN(layers=3, dim=128, lr=0.02, epochs=300, scoring="dot").fit(cat, val=(va_p, va_y))
dt = time.time() - t
print(f"GNN entraîné en {dt:.0f}s, meilleur NDCG@10 validation O*NET = {gnn.best_val:.4f}")
bundle["models"][gnn.name] = gnn
joblib.dump(bundle, config.ARTIFACTS / "models.joblib")

S = gnn.score(va_p)
s = summarize(per_query(S, relevance_from_labels(cat, va_y)), S, n_boot=50)
v = pd.read_csv(config.REPORTS / "validation_onet.csv")
v = v[v.modele != gnn.name]
row = {"modele": gnn.name, "famille": gnn.family, **{k: s[k] for k in ["HR@1", "HR@10", "NDCG@10", "MRR", "Couverture@10"]}}
pd.concat([v, pd.DataFrame([row])]).to_csv(config.REPORTS / "validation_onet.csv", index=False)

meta_p = config.ARTIFACTS / "training_meta.json"
meta = json.loads(meta_p.read_text(encoding="utf-8"))
meta["gnn"] = {"config": {"couches": 3, "dim": 128, "lr": 0.02, "epoques": 300},
               "duree_s": round(dt, 1), "historique": gnn.history}
meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print(row)
