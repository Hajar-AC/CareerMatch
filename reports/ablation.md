# Étude d'ablation — effet de chaque amélioration (NDCG@10 sur JTH)

Chaque version est entraînée sur O*NET uniquement, puis mesurée sur JTH.
Les résultats complets de chaque version sont dans `reports/v2/`, `reports/v3/` et `reports/v4/`.

| Version | Changement |
|---|---|
| v1 | cosinus classique (TF-IDF, item-kNN) ; LambdaMART ré-ordonne le top-50 de l'hybride |
| v2 | + normalisation de longueur pivotée (exposant choisi sur la validation O*NET) |
| v3 | + pseudo-candidats « randomisés » (préférence variable pour les outils courants) + LambdaMART sur le top-50 du TF-IDF |
| **v4 (finale)** | pseudo-candidats d'origine + LambdaMART sur le top-50 du TF-IDF |

### E1 — métier déclaré (26 832 candidats)

| Modèle | v1 | v2 | v3 | **v4** |
|---|---|---|---|---|
| CB TF-IDF | 0,295 | 0,478 | 0,478 | **0,478** |
| CF item-kNN | 0,297 | 0,329 | 0,329 | 0,329 |
| DL two-tower | 0,347 | 0,347 | 0,334 | 0,347 |
| Hybride | 0,369 | 0,432 | 0,419 | **0,432** |
| ML LambdaMART | 0,349 | 0,384 | **0,418** | 0,401 |

### E2 — candidatures (1 595 candidats)

| Modèle | v1 | v2 | v3 | **v4** |
|---|---|---|---|---|
| CB TF-IDF | 0,289 | 0,496 | 0,496 | **0,496** |
| CF item-kNN | 0,309 | 0,347 | 0,347 | 0,347 |
| DL two-tower | 0,364 | 0,364 | 0,353 | 0,364 |
| Hybride | 0,372 | 0,442 | 0,430 | **0,442** |
| ML LambdaMART | 0,360 | 0,397 | **0,428** | 0,408 |

## Conclusions

1. **La normalisation de longueur pivotée (v1 → v2) est l'amélioration la plus forte.** Le TF-IDF passe de 0,295 à 0,478 sur E1, soit +62 %. Le cosinus classique pénalisait les métiers qui ont une longue liste de technologies, comme Software Developers (430 technologies).
2. **LambdaMART sur le top-50 du TF-IDF (v2 → v4) aide** : +0,017 sur E1 et +0,011 sur E2. Le 1er étage TF-IDF retient plus souvent le bon métier parmi les 50 candidats que l'hybride.
3. **Les pseudo-candidats randomisés (v4 → v3) ont un effet ambigu.** Ils dégradent le deep learning (−0,013) et l'hybride (−0,013), mais améliorent LambdaMART (+0,017 à +0,020). L'hypothèse « plus d'outils courants = plus réaliste » ne se vérifie donc pas pour le réseau de neurones. La v4 est retenue parce qu'elle garde le meilleur hybride.
4. **Aucune combinaison ne dépasse le TF-IDF seul sur JTH.** Les modèles supervisés, appris sur des pseudo-candidats O*NET, souffrent de l'écart entre ces profils synthétiques et les vrais CV.

**Remarque méthodologique :** le choix entre v3 et v4 a été fait en regardant JTH. Les écarts concernés sont petits (environ 0,015) ; les chiffres de la version finale peuvent donc être très légèrement optimistes. Tous les hyperparamètres *internes* aux modèles (exposants de normalisation, poids de l'hybride, arrêt précoce du DL et de LambdaMART) ont été réglés sur O*NET uniquement.
