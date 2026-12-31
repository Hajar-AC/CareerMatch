# CareerMatch — Système de recommandation de métiers O*NET

Fusion des projets **Job_Recomd** (hghoutani-dev) et **CareerMatch** (Atimad123).
Le système recommande à un candidat les métiers O*NET qui correspondent à ses compétences,
en combinant toutes les familles de méthodes de recommandation :
popularité, content-based, filtrage collaboratif, deep learning, réseau de graphes (GNN), hybride et machine learning (learning-to-rank).

**Règle centrale :** O*NET 31.0 sert à **entraîner** tous les modèles.
JTH sert **uniquement à évaluer** les recommandations. Aucun modèle n'apprend sur JTH (un test le vérifie).

```
O*NET 31.0 ──► Préparation des métiers ──► Vecteurs métiers (910 métiers, 35 compétences, 8 645 technologies)
                                                     │
JTH ─────────► Préparation des candidats ──► Vecteurs candidats (même espace O*NET)
                                                     │
                               Modèles de recommandation (entraînés sur O*NET)
                                                     │
                                      Top-K métiers recommandés
                                                     │
                                         Évaluation avec JTH
```

---

## 1. Installation et lancement

Il faut Python 3.10 ou plus récent.

**Windows (le plus simple) :** double-cliquez sur `run_windows.bat`. Le script crée l'environnement, installe les dépendances et lance l'application.

**Manuellement :**

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt

python scripts/train.py           # (facultatif) ré-entraîne tous les modèles sur O*NET, ~10 min
python scripts/evaluate.py        # (facultatif) ré-évalue tous les modèles sur JTH, ~1 min
python backend/app.py             # lance l'application -> http://127.0.0.1:5000
python -m pytest -q               # tests
```

Les modèles entraînés (`artifacts/`) et les résultats (`reports/`) sont déjà inclus. On peut donc lancer directement `backend/app.py`.

## 2. Structure du projet

```
CareerMatch/
├── data/onet/              O*NET 31.0 préparé (métiers, compétences, vecteurs)      ← entraînement
├── data/jth/               JTH : candidats, offres, historique des candidatures     ← évaluation
├── configs/
│   ├── role_to_onet.csv    correspondance métiers JTH -> codes O*NET (84 rôles)
│   └── skill_aliases.csv   alias de compétences (react.js -> react...)
├── src/careermatch/
│   ├── onet.py             catalogue O*NET : vecteurs métiers, matrice métiers x technologies
│   ├── text.py             normalisation des compétences, soft skills -> compétences O*NET
│   ├── profile.py          vecteur candidat dans l'espace O*NET
│   ├── pseudo.py           pseudo-candidats générés depuis O*NET (données d'entraînement)
│   ├── jth.py              jeux d'évaluation JTH (E1, E2)
│   ├── metrics.py          HR@K, Precision, Recall, NDCG, MRR, MAP, couverture, IC95 bootstrap
│   ├── cv.py               lecture de CV PDF/DOCX/TXT et extraction des compétences
│   ├── service.py          service de recommandation + explications
│   └── models/
│       ├── baselines.py    hasard, popularité O*NET
│       ├── content.py      content-based : TF-IDF, vecteurs de compétences
│       ├── cf.py           filtrage collaboratif : item-kNN, factorisation ALS
│       ├── deep.py         deep learning : réseau two-tower (PyTorch)
│       ├── hybrid.py       hybride pondéré
│       └── ltr.py          machine learning : LightGBM LambdaMART
├── scripts/train.py        entraînement (O*NET uniquement)
├── scripts/evaluate.py     évaluation (JTH uniquement)
├── backend/app.py          API REST Flask
├── frontend/               interface web (HTML/CSS/JS, sans étape de build)
├── artifacts/              modèles entraînés
├── reports/                résultats, figures, journaux
└── tests/                  tests pytest
```

## 3. Données

**O*NET 31.0 (entraînement).** On garde les 910 métiers éligibles à la recommandation. Chaque métier est décrit par :
- un vecteur de **35 compétences** O*NET (importance × niveau, normalisés) ;
- sa liste de **technologies** (8 645 technologies distinctes, pondérées : +1 si « hot », +1 si « in demand ») ;
- un titre, une description et l'importance (1 à 5) de chaque compétence.

**JTH (évaluation).** 37 554 candidats, 6 011 offres et 42 288 candidatures.
- **Entrée du modèle :** uniquement les compétences du candidat (`skills`, `llm_hard_skills`, `llm_programming_languages`, `llm_tools_technologies`, `llm_soft_skills`).
- **Vérité terrain :** le métier JTH est traduit en code O*NET grâce à `configs/role_to_onet.csv`, qui contient les 71 rôles de CareerMatch plus 13 rôles fréquents ajoutés (marqués `ajout`).

Le métier du candidat (`job_category`) n'est **jamais** donné en entrée : ce serait une fuite d'information.

Il y a deux scénarios d'évaluation :

| Scénario | Vérité terrain | Candidats |
|---|---|---|
| **E1 — métier déclaré** | métier actuel du candidat | 26 832 |
| **E2 — candidatures** | métiers des offres où le candidat a progressé (CV envoyé = 1, entretien = 2, offre = 3, pertinence graduée) | 1 595 |

## 4. Méthodes

| Famille | Modèle | Principe | Ce qu'il apprend sur O*NET |
|---|---|---|---|
| Référence | `random` | ordre aléatoire | — |
| Popularité | `popularity` | métiers ayant le plus de technologies « in demand » / « hot » (même liste pour tous) | signal de demande O*NET |
| Content-based | `cb_tfidf` | TF-IDF (mots + bigrammes) entre les compétences du candidat et la fiche métier, avec normalisation de longueur pivotée | vocabulaire et IDF des fiches O*NET |
| Content-based | `cb_competences` | cosinus dans l'espace des 35 compétences O*NET ; le candidat y est projeté via ses soft skills et via ses technologies | profil de compétences moyen de chaque technologie |
| Filtrage collaboratif | `cf_itemknn` | voisinage item-item sur la matrice d'interactions implicites métiers × technologies | similarités de co-usage entre technologies |
| Filtrage collaboratif | `cf_als` | factorisation matricielle implicite (ALS, Hu-Koren-Volinsky), candidat projeté par *fold-in* | facteurs latents (64 dimensions) |
| Deep learning | `dl_two_tower` | réseau two-tower PyTorch (embeddings de technologies + MLP), softmax sur les 910 métiers | entraîné sur 136 502 pseudo-candidats |
| Hybride | `hybrid_weighted` | somme pondérée des z-scores des 6 modèles ci-dessus | poids appris sur 27 237 pseudo-candidats |
| Réseau de graphes | `gnn_lightgcn` | LightGCN sur le graphe métiers–technologies–compétences, appris par prédiction de liens (perte BPR à deux termes) ; le candidat est un nouveau nœud | structure du graphe O*NET, **sans pseudo-candidats** |
| Machine learning | `ml_lambdamart` | LightGBM LambdaMART qui ré-ordonne le top-50 du TF-IDF à partir des signaux de toutes les méthodes (21 caractéristiques) | entraîné sur 27 237 autres pseudo-candidats |

**Le filtrage collaboratif sans utilisateurs.** O*NET ne contient aucun historique d'utilisateurs. On considère donc la matrice « le métier X utilise la technologie Y » comme une matrice d'interactions implicites : les métiers jouent le rôle des utilisateurs, les technologies celui des items. Le candidat est un nouvel utilisateur dont on connaît quelques items.

**Les pseudo-candidats O*NET (données d'entraînement supervisées).** Pour chaque métier, on tire au hasard 2 à 12 de ses technologies (les « hot » et « in demand » plus souvent) et 0 à 4 de ses compétences importantes. On ajoute un peu de bruit : des outils courants et des soft skills génériques. Le métier d'origine sert d'étiquette.

Le nombre de pseudo-candidats par métier suit la demande O*NET. Quatre lots de graines différentes sont générés (train, tune, ltr, val), sans recouvrement. Tous les hyperparamètres sont choisis sur la **validation O*NET**.

## 5. Résultats

Tableaux complets avec intervalles de confiance : `reports/resultats_jth.md`. En cas d'égalité de scores, le rang et le MRR sont calculés en espérance sous un départage aléatoire des ex aequo. Figures : `reports/figures/`.

### Évaluation sur JTH — E1 métier déclaré (26 832 candidats)

| Modèle | Famille | HR@1 | HR@10 | NDCG@10 [IC95] | MRR | Couverture@10 |
|---|---|---|---|---|---|---|
| Hasard | Référence | 0,002 | 0,018 | 0,006 | 0,012 | 100 % |
| Popularité O*NET | Popularité | 0,144 | 0,656 | 0,354 [0,350-0,358] | 0,308 | 1 % |
| **CB TF-IDF** | Content-based | **0,294** | **0,786** | **0,478** [0,474-0,482] | **0,455** | 66 % |
| CB compétences | Content-based | 0,030 | 0,236 | 0,087 | 0,099 | 60 % |
| CF item-kNN | Collaborative filtering | 0,182 | 0,608 | 0,329 | 0,315 | 49 % |
| CF ALS | Collaborative filtering | 0,068 | 0,396 | 0,176 | 0,173 | 78 % |
| DL two-tower | Deep learning | 0,173 | 0,662 | 0,347 | 0,327 | 57 % |
| Hybride | Hybride | 0,256 | 0,744 | 0,432 [0,428-0,437] | 0,414 | 53 % |
| ML LambdaMART | Machine learning | 0,222 | 0,715 | 0,401 [0,397-0,406] | 0,383 | 67 % |
| GNN LightGCN | Réseau de graphes | 0,271 | 0,710 | 0,431 [0,427-0,435] | 0,413 | 42 % |

### Évaluation sur JTH — E2 candidatures (1 595 candidats)

| Modèle | HR@1 | HR@10 | NDCG@10 [IC95] | MRR |
|---|---|---|---|---|
| Popularité O*NET | 0,107 | 0,764 | 0,410 [0,397-0,424] | 0,313 |
| CB TF-IDF | 0,244 | **0,820** | 0,496 [0,480-0,512] | 0,431 |
| Hybride | 0,200 | 0,764 | 0,442 [0,426-0,458] | 0,381 |
| ML LambdaMART | 0,163 | 0,736 | 0,408 | 0,346 |
| **GNN LightGCN** | **0,305** | 0,786 | **0,510** [0,493-0,526] | **0,460** |
| DL two-tower | 0,135 | 0,683 | 0,364 | 0,305 |

### Validation interne sur O*NET (13 655 pseudo-candidats jamais vus)

| Modèle | HR@1 | HR@10 | NDCG@10 | MRR |
|---|---|---|---|---|
| CB TF-IDF | 0,419 | 0,714 | 0,462 | 0,517 |
| CF item-kNN | 0,408 | 0,694 | 0,446 | 0,500 |
| DL two-tower | 0,544 | 0,808 | 0,584 | 0,635 |
| **Hybride** | **0,595** | **0,829** | **0,615** | **0,675** |
| ML LambdaMART | 0,602 | 0,808 | 0,609 | 0,674 |
| GNN LightGCN | 0,280 | 0,610 | 0,343 | 0,389 |

### Analyse

1. **Tous les modèles battent largement le hasard.** Sur E1, TF-IDF, l'hybride et LambdaMART battent aussi la popularité, avec des intervalles de confiance qui ne se chevauchent pas. Sur E2, LambdaMART est à égalité avec la popularité en NDCG@10, mais la dépasse en MRR. Les modèles CB compétences et CF ALS, seuls, restent en dessous de la popularité.
2. **Le meilleur modèle sur JTH est le content-based TF-IDF** (NDCG@10 = 0,478, le vrai métier est dans le top-10 pour 79 % des candidats). L'hybride arrive deuxième (0,432).
3. **Sur la validation O*NET, l'ordre est inversé :** hybride ≈ LambdaMART > deep learning > TF-IDF. Les modèles supervisés sont appris sur des pseudo-candidats et collent à cette distribution synthétique. Les vrais CV JTH sont différents : ils citent surtout des technologies très courantes (python, javascript, git) qui existent dans beaucoup de métiers. Le modèle non supervisé (TF-IDF) généralise mieux. C'est l'enseignement principal du projet : **avec la contrainte « entraînement O*NET / évaluation JTH », l'écart de domaine entre données d'entraînement et données réelles décide des performances.**
4. **La popularité est une référence forte sur JTH** (HR@10 = 0,66 à 0,76), car JTH ne contient presque que des métiers informatiques et que Software Developers représente environ 48 % des cas. En revanche, elle recommande les mêmes 10 métiers à tout le monde (couverture de 1 %). Les modèles personnalisés couvrent 50 à 80 % du catalogue.
5. **Le GNN, appris sans pseudo-candidats, échappe à l'écart de domaine.** C'est le seul modèle appris qui progresse en passant d'O*NET (0,343) à JTH (0,431). En E2, il obtient le meilleur NDCG@10 (0,510), à égalité statistique avec le TF-IDF (0,496 ; écart +0,014, IC [−0,001 ; 0,030]). Il est le meilleur sur les profils riches (13 technologies ou plus : 0,630) mais faible sur les profils pauvres (0,174). L'ajouter à l'hybride ne fait gagner que 0,007 à 0,008.
6. **Au niveau des groupes de métiers O*NET** (`reports/resultats_jth_groupes.csv`), les scores montent (TF-IDF : 0,623 en E1) mais la popularité devient la plus forte au niveau du groupe détaillé (0,647), car les métiers les plus fréquents de JTH sont dans le même groupe 15-125. L'hybride est le meilleur au niveau du groupe mineur (0,801). L'apport des modèles personnalisés tient donc surtout à leur capacité à distinguer des métiers proches à l'intérieur de l'informatique.
7. **Le pire et le meilleur cas par métier** sont dans `reports/par_metier_*.csv`. Avec l'hybride, Web Developers est très bien reconnu (HR@10 = 0,97), alors que Project Management Specialists l'est beaucoup moins (0,47) : son profil de compétences est générique.

## 6. Transparence sur la démarche et étude d'ablation

Le projet a connu 4 versions, toutes entraînées sur O*NET et mesurées sur JTH. Le détail est dans `reports/ablation.md`.

| Version | Changement | NDCG@10 E1 TF-IDF / Hybride / LambdaMART |
|---|---|---|
| v1 | cosinus classique | 0,295 / 0,369 / 0,349 |
| v2 | + normalisation de longueur pivotée | 0,478 / 0,432 / 0,384 |
| v3 | + pseudo-candidats randomisés + LambdaMART sur le top-50 TF-IDF | 0,478 / 0,419 / 0,418 |
| **v4 (finale)** | pseudo-candidats d'origine + LambdaMART sur le top-50 TF-IDF | **0,478 / 0,432 / 0,401** |

- **Normalisation de longueur (v2).** On a constaté sur un profil Python écrit à la main que le cosinus pénalisait les métiers qui listent beaucoup de technologies (Software Developers en a 430). L'exposant (0,5 pour TF-IDF, 0,9 pour item-kNN) a été **choisi sur la validation O*NET**.
- **Pseudo-candidats randomisés (v3).** C'était une hypothèse posée à l'avance : les vrais CV citent surtout des outils courants. Elle n'a pas aidé le deep learning et a été abandonnée.
- **Pondération par la demande.** La pondération des pseudo-candidats selon la demande O*NET a été décidée après avoir vu, lors d'un premier test, que la popularité était forte sur JTH.
- **Choix de la version.** Le choix entre v3 et v4 a été fait en regardant JTH ; les écarts sont d'environ 0,015. Tous les hyperparamètres internes aux modèles sont réglés sur O*NET uniquement.
- **Modèle par défaut.** C'est l'**hybride**, car il combine toutes les méthodes et produit les explications. Le TF-IDF obtient de meilleurs scores sur JTH ; on peut changer de modèle dans l'interface.

## 7. Limites et pistes d'amélioration

- **Bruit dans la vérité terrain.** La correspondance des rôles JTH vers O*NET est un choix humain. Par exemple, « embedded system engineer » est relié à Software Developers.
- **Bruit dans O*NET.** Certaines fiches listent beaucoup de technologies informatiques, par exemple *Career/Technical Education Teachers*. Elles remontent parfois pour des profils de développeurs.
- **Écart de domaine des pseudo-candidats.** C'est la limite principale. Favoriser les outils courants n'a pas suffi (v3). Une piste serait d'imiter la façon dont un candidat décrit une technologie : un mot court (« sql ») qui correspond à plusieurs entrées O*NET.
- **Embeddings de phrases.** Des embeddings pré-entraînés (sentence-transformers, comme dans Job_Recomd) pourraient enrichir le modèle de contenu. Ils n'ont pas été utilisés ici car le modèle n'était pas téléchargeable dans l'environnement de développement.


> **Saisie dans l'application.** Les frameworks absents d'O*NET (Laravel, FastAPI, Next.js, Express…) sont reliés à la technologie O*NET sur laquelle ils reposent (PHP, Python, React, Node.js), Agile/Scrum ne sont pas rapprochés de logiciels homonymes et les coordonnées du CV sont ignorées (`src/careermatch/app_skills.py`). Ce traitement est propre à l'application : l'entraînement, l'évaluation et la démo JTH ne l'utilisent pas.


## 8. API

| Méthode | URL | Description |
|---|---|---|
| GET | `/api/health` | état du service |
| GET | `/api/models` | liste des modèles |
| POST | `/api/recommend` | `{"skills": "python, docker, sql", "model": "hybrid_weighted", "k": 10}` |
| POST | `/api/recommend/cv` | formulaire multipart, champ `cv` (PDF/DOCX/TXT) |
| GET | `/api/jth/sample?n=12` | candidats JTH tirés au hasard (démo) |
| GET | `/api/jth/candidates/<id>` | recommandations + vérité terrain d'un candidat JTH |
| GET | `/api/evaluation` | résultats d'évaluation |

Chaque recommandation est expliquée : les technologies communes, les compétences clés O*NET (possédées ou non), les technologies à acquérir et le signal de chaque méthode.

## 9. Origine du code

| Élément | Origine |
|---|---|
| Données O*NET préparées, données JTH, idée de l'architecture O*NET + JTH | Job_Recomd |
| Correspondance rôles → O*NET, alias de compétences, API Flask, lecture de CV, protocole d'évaluation rigoureux (IC bootstrap) | CareerMatch |
| Pseudo-candidats, CF sur la matrice métiers × technologies, deep learning two-tower, hybride, LambdaMART, évaluation E1/E2, interface | nouveau (fusion) |
