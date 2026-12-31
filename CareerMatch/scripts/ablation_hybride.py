"""Ablation leave-one-out de l'hybride : on retire une méthode, on ré-apprend les poids
sur O*NET (lot « tune »), puis on mesure sur JTH. -> reports/article/ablation_hybride.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib, numpy as np, pandas as pd
from careermatch import config
from careermatch.jth import load_jth_eval
from careermatch.metrics import per_query
from careermatch.models.base import zscore
from careermatch.models.hybrid import WeightedHybrid
from careermatch.onet import OnetCatalog
from careermatch.pseudo import generate

cat = OnetCatalog()
models = joblib.load(config.ARTIFACTS / "models.joblib")["models"]
hyb = models["hybrid_weighted"]
comps = hyb.components
tu_p, tu_y = generate(cat, 30, seed=1)
Zt = [zscore(c.score(tu_p)) for c in comps]
sets = load_jth_eval(cat)
Zj = {n: [zscore(c.score(e.profiles)) for c in comps] for n, e in sets.items()}
rows = []
for drop in [None] + [c.name for c in comps]:
    keep = [i for i, c in enumerate(comps) if c.name != drop]
    h = WeightedHybrid([comps[i] for i in keep])
    h.fit(cat, cached=[Zt[i] for i in keep], train_labels=tu_y)
    for n, e in sets.items():
        S = h.combine([Zj[n][i] for i in keep])
        pq = per_query(S, e.relevance, ks=(10,))
        rows.append({"retire": drop or "(aucun)", "scenario": n, "NDCG@10": pq["NDCG@10"].mean(),
                     "MRR": pq["MRR"].mean(), "poids": h.weight_table()})
# variante : hybride + GNN (poids réappris sur O*NET)
gnn = models["gnn_lightgcn"]
Zt_g = Zt + [zscore(gnn.score(tu_p))]
Zj_g = {n: Zj[n] + [zscore(gnn.score(e.profiles))] for n, e in sets.items()}
h = WeightedHybrid(comps + [gnn]); h.fit(cat, cached=Zt_g, train_labels=tu_y)
for n, e in sets.items():
    pq = per_query(h.combine(Zj_g[n]), e.relevance, ks=(10,))
    rows.append({"retire": "(+gnn)", "scenario": n, "NDCG@10": pq["NDCG@10"].mean(),
                 "MRR": pq["MRR"].mean(), "poids": h.weight_table()})
d = pd.DataFrame(rows); d.to_csv(config.REPORTS / "article" / "ablation_hybride.csv", index=False)
print(d.drop(columns="poids").round(3).to_string(index=False))
for r in rows[::2]: print(r["retire"], r["poids"])
