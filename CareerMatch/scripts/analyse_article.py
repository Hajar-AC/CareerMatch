"""Analyses complémentaires pour l'article (tests appariés, HR@k, coûts, richesse du profil,
choix de gamma sur O*NET, écart de domaine). Toutes les sorties vont dans reports/article/.

    python scripts/analyse_article.py
"""
from __future__ import annotations

import io
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from careermatch import config
from careermatch.jth import load_jth_eval
from careermatch.metrics import per_query, topk
from careermatch.models.base import zscore
from careermatch.models.hybrid import fast_ndcg10
from careermatch.onet import OnetCatalog
from careermatch.pseudo import generate

OUT = config.REPORTS / "article"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["random", "popularity", "cb_tfidf", "cb_competences", "cf_itemknn", "cf_als",
         "dl_two_tower", "hybrid_weighted", "ml_lambdamart", "gnn_lightgcn"]
BASE = ORDER[:7]
B = 2000
rng = np.random.default_rng(0)


def all_scores(models, profiles, chunk=4000):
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
    return out


def hit_prob(k, g, e, r):
    """P(rang du 1er pertinent <= k) avec départage aléatoire des ex aequo."""
    m = min(max(k - g, 0), e)
    if m == 0:
        return 0.0
    p_none = 1.0
    for i in range(m):          # proba que les m premières places du groupe soient non pertinentes
        if e - r - i <= 0:
            return 1.0
        p_none *= (e - r - i) / (e - i)
    return 1.0 - p_none


def paired(a, b, n_boot=B, alpha=0.05):
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


def main():
    cat = OnetCatalog()
    models = joblib.load(config.ARTIFACTS / "models.joblib")["models"]
    sets = load_jth_eval(cat)
    res = {}

    # ------------------------------------------------ détails par requête + HR@k + richesse
    hrk_rows, sig_rows, rich_rows, occ_rows = [], [], [], []
    for name, es in sets.items():
        chunks = all_scores(models, es.profiles)
        details = {}
        for m in ORDER:
            pqs, ranks = [], []
            off = 0
            for S in chunks[m]:
                pqs.append(per_query(S, es.relevance[off:off + len(S)], ks=(1, 3, 5, 10, 20)))
                off += len(S)
            pq = pd.concat(pqs, ignore_index=True)
            details[m] = pq
            G, E, Rt = pq["g"].to_numpy(), pq["e"].to_numpy(), pq["r_tie"].to_numpy()
            for k in range(1, 21):
                hrk_rows.append({"scenario": name, "modele": m, "k": k, "HR": float(np.mean(
                    [hit_prob(k, g, e, r) for g, e, r in zip(G, E, Rt)]))})
        det = pd.DataFrame({f"{m}__{c}": details[m][c] for m in ORDER for c in ("NDCG@10", "MRR", "HR@10", "rank")})
        det.to_csv(OUT / f"details_{name}.csv", index=False)

        # tests appariés (bootstrap, 2000 tirages) contre popularité et contre TF-IDF
        n_comp = len(ORDER) - 1
        for ref in ("popularity", "cb_tfidf"):
            for m in ORDER:
                if m == ref:
                    continue
                for met in ("NDCG@10", "MRR"):
                    a, b = details[m][met].to_numpy(), details[ref][met].to_numpy()
                    d, lo, hi = paired(a, b)
                    _, blo, bhi = paired(a, b, alpha=0.05 / n_comp)
                    sig_rows.append({"scenario": name, "reference": ref, "modele": m, "metrique": met,
                                     "ecart": d, "ic_bas": lo, "ic_haut": hi,
                                     "ic_bonf_bas": blo, "ic_bonf_haut": bhi,
                                     "significatif": not (lo <= 0 <= hi),
                                     "significatif_bonferroni": not (blo <= 0 <= bhi)})

        # richesse du profil (nombre de compétences reconnues comme technologies O*NET)
        nmatch = np.array([len(p.matched) for p in es.profiles])
        bins = pd.cut(nmatch, [-1, 3, 7, 12, 1000], labels=["0-3", "4-7", "8-12", "13+"])
        for m in ORDER:
            g = details[m].assign(bin=bins).groupby("bin", observed=True)
            for b, d in g:
                rich_rows.append({"scenario": name, "modele": m, "classe": str(b), "n": len(d),
                                  "NDCG@10": d["NDCG@10"].mean(), "HR@10": d["HR@10"].mean()})
        # par métier cible (E1)
        if name.startswith("E1"):
            tgt = [cat.titles[max(r, key=r.get)] for r in es.relevance]
            for m in ("popularity", "cb_tfidf", "hybrid_weighted", "ml_lambdamart", "gnn_lightgcn"):
                d = details[m].assign(cible=tgt).groupby("cible").agg(n=("HR@10", "size"), HR10=("HR@10", "mean"),
                                                                       NDCG10=("NDCG@10", "mean"))
                d["modele"] = m
                occ_rows.append(d.reset_index())
            # exemples qualitatifs
            ex = []
            S_t = chunks["cb_tfidf"][0]; S_h = chunks["hybrid_weighted"][0]
            for q in (3, 1210, 2604):
                ex.append({"competences": es.profiles[q].skills[:10],
                           "verite": [cat.titles[i] for i in es.relevance[q]],
                           "tfidf": [cat.titles[i] for i in topk(S_t[q:q + 1], 3)[0]],
                           "hybride": [cat.titles[i] for i in topk(S_h[q:q + 1], 3)[0]]})
            res["exemples"] = ex
        res[f"stats_{name}"] = {
            "n": len(es.profiles),
            "n_metiers_cibles": len({i for r in es.relevance for i in r}),
            "part_software_dev": float(np.mean([cat.code_to_idx["15-1252.00"] in r for r in es.relevance])),
            "competences_med": float(np.median([len(p.skills) for p in es.profiles])),
            "technos_reconnues_med": float(np.median(nmatch)),
        }

    pd.DataFrame(hrk_rows).to_csv(OUT / "hr_at_k.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(OUT / "tests_apparies.csv", index=False)
    pd.DataFrame(rich_rows).to_csv(OUT / "richesse_profil.csv", index=False)
    pd.concat(occ_rows).to_csv(OUT / "par_metier_E1.csv", index=False)

    # ------------------------------------------------ reconnaissance des compétences JTH
    from careermatch.jth import candidate_skills
    from careermatch.text import generic_to_onet
    cand = pd.read_csv(config.JTH_CANDIDATES)
    tot = rec_t = rec_g = 0
    for row in cand.sample(5000, random_state=0).to_dict("records"):
        for s in candidate_skills(row):
            tot += 1
            if generic_to_onet(s):
                rec_g += 1
            elif cat.match_skill(s):
                rec_t += 1
    res["reconnaissance"] = {"total": tot, "techno": rec_t / tot, "transverse": rec_g / tot}

    # ------------------------------------------------ coûts : latence, taille
    P = sets["E1_metier_declare"].profiles[:2000]
    cost = []
    hyb = models["hybrid_weighted"]
    for m in ORDER:
        t = time.perf_counter()
        if m == "hybrid_weighted":
            hyb.score(P)
        else:
            models[m].score(P)
        dt = (time.perf_counter() - t) / len(P) * 1000
        if m in ("hybrid_weighted", "ml_lambdamart"):
            obj = hyb.weights if m == "hybrid_weighted" else models[m].model
        else:
            obj = models[m]
        size = len(pickle.dumps(obj)) / 1e6
        cost.append({"modele": m, "latence_ms_par_candidat": dt, "taille_Mo": size})
    pd.DataFrame(cost).to_csv(OUT / "couts.csv", index=False)

    old = json.loads((OUT / "stats.json").read_text(encoding="utf-8")) if (OUT / "stats.json").exists() else {}
    if (OUT / "gamma_onet.csv").exists() and "temps_hybride_s" in old:
        res["temps_hybride_s"] = old["temps_hybride_s"]
        (OUT / "stats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    # ------------------------------------------------ choix de gamma sur la validation O*NET
    vp, vy = generate(cat, 15, seed=2)
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, norm=None, token_pattern=r"(?u)[a-z0-9+#.]{1,}")
    Mr = vec.fit_transform(cat.documents)
    Xr = normalize(vec.transform([p.text for p in vp]))
    nr = np.sqrt(np.asarray(Mr.multiply(Mr).sum(1)).ravel()) + 1e-9
    knn = models["cf_itemknn"]
    from careermatch.profile import items_matrix
    Xi = items_matrix(vp, cat.n_items)
    Xe = Xi + knn.beta * normalize(Xi @ knn.S, norm="max")
    Xe = normalize(sp.csr_matrix(Xe.multiply(knn.idf[None, :])))
    O = sp.csr_matrix(cat.R.multiply(knn.idf[None, :]))
    no = np.sqrt(np.asarray(O.multiply(O).sum(1)).ravel()) + 1e-9
    gam = []
    for g in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        S = (Xr @ (sp.diags(1 / nr ** g) @ Mr).T).toarray()
        S2 = (Xe @ (sp.diags(1 / no ** g) @ O).T).toarray()
        gam.append({"gamma": g, "tfidf": fast_ndcg10(S, vy), "itemknn": fast_ndcg10(S2, vy)})
    pd.DataFrame(gam).to_csv(OUT / "gamma_onet.csv", index=False)

    # ------------------------------------------------ temps d'apprentissage de l'hybride
    tu_p, tu_y = generate(cat, 30, seed=1)
    from careermatch.models.hybrid import WeightedHybrid
    t = time.perf_counter()
    WeightedHybrid(hyb.components).fit(cat, tu_p, tu_y)
    res["temps_hybride_s"] = time.perf_counter() - t

    (OUT / "stats.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
